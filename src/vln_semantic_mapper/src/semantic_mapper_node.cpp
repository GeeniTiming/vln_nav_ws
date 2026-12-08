#include "vln_semantic_mapper/semantic_mapper_node.hpp"

namespace
{
    std::size_t curl_write_cb(void *contents, std::size_t size, std::size_t nmemb, void *userp)
    {
        std::size_t total = size * nmemb;
        static_cast<std::string *>(userp)->append(static_cast<char *>(contents), total);
        return total;
    }
} // namespace

SemanticMapperNode::SemanticMapperNode()
    : Node("semantic_mapper"), fx_(0.0), fy_(0.0), cx_(0.0), cy_(0.0), has_camera_info_(false), busy_(false), curl_(nullptr), next_id_(0), auto_classes_(false), health_state_(HealthState::Unknown)
{
    this->declare_parameter("detect_url", "http://127.0.0.1:8001/detect");
    this->declare_parameter("classes", "auto");
    this->declare_parameter("conf", 0.35);
    this->declare_parameter("process_interval", 0.5);
    this->declare_parameter("merge_distance", 1.2);
    this->declare_parameter("rgb_topic", "/camera/image_raw");
    this->declare_parameter("depth_topic", "/camera/depth/image_raw");
    this->declare_parameter("camera_info_topic", "/camera/camera_info");
    this->declare_parameter("map_topic", "/map");
    this->declare_parameter("map_frame", "map");
    rgb_topic_ = this->get_parameter("rgb_topic").as_string();
    depth_topic_ = this->get_parameter("depth_topic").as_string();
    camera_info_topic_ = this->get_parameter("camera_info_topic").as_string();
    map_topic_ = this->get_parameter("map_topic").as_string();
    map_frame_ = this->get_parameter("map_frame").as_string();
    detect_url_ = this->get_parameter("detect_url").as_string();
    classes_ = this->get_parameter("classes").as_string();
    health_url_ = detect_url_;
    auto detect_pos = health_url_.rfind("/detect");
    if (detect_pos != std::string::npos && detect_pos + 7 == health_url_.size())
    {
        health_url_.replace(detect_pos, 7, "/health");
    }
    else
    {
        health_url_ += "/health";
    }
    if (classes_.empty() || classes_ == "auto")
    {
        auto_classes_ = true;
        classes_.clear();
    }
    conf_ = this->get_parameter("conf").as_double();
    process_interval_ = this->get_parameter("process_interval").as_double();
    merge_distance_ = this->get_parameter("merge_distance").as_double();
    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    last_process_time_ = std::chrono::steady_clock::now() - std::chrono::seconds(10);
    info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        camera_info_topic_, 10,
        [this](const sensor_msgs::msg::CameraInfo::ConstSharedPtr &msg)
        {
            this->info_cb(msg);
        });
    rgb_sub_.subscribe(this, rgb_topic_);
    depth_sub_.subscribe(this, depth_topic_);
    sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(SyncPolicy(10), rgb_sub_, depth_sub_);
    sync_->setMaxIntervalDuration(rclcpp::Duration::from_seconds(0.1));
    sync_->registerCallback(std::bind(&SemanticMapperNode::rgbd_cb, this, std::placeholders::_1, std::placeholders::_2));
    curl_global_init(CURL_GLOBAL_DEFAULT);
    curl_ = curl_easy_init();
    health_timer_ = this->create_wall_timer(
        std::chrono::seconds(3),
        [this]()
        {
            this->check_perception_health();
        });
    rclcpp::QoS map_qos(1);
    map_qos.transient_local();
    map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
        map_topic_, map_qos,
        [this](const nav_msgs::msg::OccupancyGrid::ConstSharedPtr &msg)
        {
            latest_map_ = msg;
        });
    rclcpp::QoS graph_qos(1);
    graph_qos.transient_local().reliable();
    graph_pub_ = this->create_publisher<vln_interfaces::msg::SemanticSceneGraph>("/semantic_map/scene_graph", graph_qos);
    marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/semantic_map/markers", 10);
    set_vocab_srv_ = this->create_service<vln_interfaces::srv::SetVocab>(
        "/semantic_map/set_vocab",
        [this](vln_interfaces::srv::SetVocab::Request::SharedPtr request, vln_interfaces::srv::SetVocab::Response::SharedPtr response)
        {
            std::string joined;
            for (std::size_t i = 0; i < request->classes.size(); i++)
            {
                if (i > 0)
                {
                    joined += ",";
                }
                joined += request->classes[i];
            }
            if (joined.empty())
            {
                response->success = false;
                response->message = "Empty classes list";
                return;
            }
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                classes_ = joined;
            }
            response->success = true;
            response->message = "Updated vocab: " + joined;
            RCLCPP_INFO(this->get_logger(), "%s", response->message.c_str());
        });
    reset_srv_ = this->create_service<std_srvs::srv::Trigger>("/semantic_map/reset", [this](std_srvs::srv::Trigger::Request::SharedPtr request, std_srvs::srv::Trigger::Response::SharedPtr response)
                                                              {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            objects_.clear();
            next_id_ = 0;
        }
        visualization_msgs::msg::MarkerArray ma;
        visualization_msgs::msg::Marker clear_m;
        clear_m.action = visualization_msgs::msg::Marker::DELETEALL;
        ma.markers.push_back(clear_m);
        marker_pub_->publish(ma);
        vln_interfaces::msg::SemanticSceneGraph empty_graph;
        empty_graph.header.stamp = this->now();
        empty_graph.header.frame_id = map_frame_;
        graph_pub_->publish(empty_graph);
        response->success = true;
        response->message = "Semantic map reset";
        RCLCPP_INFO(this->get_logger(), "%s", response->message.c_str()); });
    RCLCPP_INFO(this->get_logger(), "SemanticMapperNode started!");
}

SemanticMapperNode::~SemanticMapperNode()
{
    if (health_timer_)
    {
        health_timer_->cancel();
    }
    if (curl_)
    {
        curl_easy_cleanup(curl_);
    }
    curl_global_cleanup();
}

void SemanticMapperNode::info_cb(const sensor_msgs::msg::CameraInfo::ConstSharedPtr &msg)
{
    if (has_camera_info_)
    {
        return;
    }
    fx_ = msg->k[0];
    fy_ = msg->k[4];
    cx_ = msg->k[2];
    cy_ = msg->k[5];
    has_camera_info_ = true;
    RCLCPP_INFO(this->get_logger(), "Got CameraInfo: fx=%f, fy=%f, cx=%f, cy=%f", fx_, fy_, cx_, cy_);
}

void SemanticMapperNode::rgbd_cb(const sensor_msgs::msg::Image::ConstSharedPtr &rgb_msg, const sensor_msgs::msg::Image::ConstSharedPtr &depth_msg)
{
    if (!has_camera_info_ || busy_)
    {
        return;
    }
    auto now = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration_cast<std::chrono::duration<double>>(now - last_process_time_).count();
    if (elapsed < process_interval_)
    {
        return;
    }
    geometry_msgs::msg::TransformStamped transform;
    const std::string cam_frame = rgb_msg->header.frame_id;
    try
    {
        transform = tf_buffer_->lookupTransform(map_frame_, cam_frame, rgb_msg->header.stamp, tf2::durationFromSec(0.15));
    }
    catch (const tf2::TransformException &)
    {
        try
        {
            transform = tf_buffer_->lookupTransform(map_frame_, cam_frame, tf2::TimePointZero, tf2::durationFromSec(0.15));
        }
        catch (const tf2::TransformException &e)
        {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "TF lookup %s<-%s failed: %s", map_frame_.c_str(), cam_frame.c_str(), e.what());
            return;
        }
    }
    busy_ = true;
    last_process_time_ = now;
    try
    {
        cv::Mat bgr = cv_bridge::toCvCopy(rgb_msg, "bgr8")->image;
        cv::Mat depth = cv_bridge::toCvCopy(depth_msg)->image;
        if (depth.type() == CV_16UC1)
        {
            depth.convertTo(depth, CV_32FC1, 0.001);
        }
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        nlohmann::json detection_json;
        if (this->call_detect_api(bgr, detection_json))
        {
            std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
            double latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            int valid_count = 0;
            for (const auto &det : detection_json.at("detections"))
            {
                const std::string label = det.at("label").get<std::string>();
                const auto &bbox = det.at("bbox");
                double x1 = bbox.at(0).get<double>();
                double y1 = bbox.at(1).get<double>();
                double x2 = bbox.at(2).get<double>();
                double y2 = bbox.at(3).get<double>();
                const float score = det.at("score").get<float>();
                float median_z = 0.0f;
                if (!this->compute_median_depth(depth, x1, y1, x2, y2, median_z))
                {
                    continue;
                }
                const double u = (x1 + x2) * 0.5;
                const double v = (y1 + y2) * 0.5;
                geometry_msgs::msg::PointStamped pt_cam;
                pt_cam.header = rgb_msg->header;
                pt_cam.point.x = (u - cx_) * median_z / fx_;
                pt_cam.point.y = (v - cy_) * median_z / fy_;
                pt_cam.point.z = median_z;
                geometry_msgs::msg::PointStamped pt_map;
                tf2::doTransform(pt_cam, pt_map, transform);
                float cam_x = transform.transform.translation.x;
                float cam_y = transform.transform.translation.y;
                if (is_occluded_by_wall(cam_x, cam_y, pt_map.point.x, pt_map.point.y))
                {
                    continue;
                }
                valid_count++;
                this->update_scene_graph(label, pt_map.point, score);
                RCLCPP_INFO(this->get_logger(), "[%s] score=%.2f -> map(%.2f, %.2f, %.2f)", label.c_str(), score, pt_map.point.x, pt_map.point.y, pt_map.point.z);
            }
            this->publish_outputs();
            auto t2 = std::chrono::steady_clock::now();
            double proj_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            if (valid_count > 0)
            {
                std::string backend = detection_json.value("backend", "unknown");
                RCLCPP_INFO(this->get_logger(), "Detected %d objs | HTTP(%s): %.1f ms | C++ 3D-proj: %.3f ms", valid_count, backend.c_str(), latency_ms, proj_ms);
            }
        }
    }
    catch (const std::exception &e)
    {
        RCLCPP_WARN(this->get_logger(), "cv_bridge error: %s", e.what());
    }
    busy_ = false;
}

bool SemanticMapperNode::call_detect_api(const cv::Mat &bgr, nlohmann::json &out_json)
{
    std::vector<u_char> jpg_buf;
    cv::imencode(".jpg", bgr, jpg_buf, {cv::IMWRITE_JPEG_QUALITY, 85});
    curl_mime *mime = curl_mime_init(curl_);
    curl_mimepart *part = curl_mime_addpart(mime);
    curl_mime_name(part, "image");
    curl_mime_filename(part, "frame.jpg");
    curl_mime_type(part, "image/jpeg");
    curl_mime_data(part, reinterpret_cast<const char *>(jpg_buf.data()), jpg_buf.size());
    std::string classes_copy;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        classes_copy = classes_;
    }
    part = curl_mime_addpart(mime);
    curl_mime_name(part, "classes");
    curl_mime_data(part, classes_copy.c_str(), CURL_ZERO_TERMINATED);
    part = curl_mime_addpart(mime);
    curl_mime_name(part, "conf");
    curl_mime_data(part, std::to_string(conf_).c_str(), CURL_ZERO_TERMINATED);
    std::string response_str;
    curl_easy_setopt(curl_, CURLOPT_URL, detect_url_.c_str());
    curl_easy_setopt(curl_, CURLOPT_MIMEPOST, mime);
    curl_easy_setopt(curl_, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(curl_, CURLOPT_WRITEDATA, &response_str);
    curl_easy_setopt(curl_, CURLOPT_TIMEOUT_MS, 2000L);
    CURLcode res = curl_easy_perform(curl_);
    long http_code = 0;
    curl_easy_getinfo(curl_, CURLINFO_RESPONSE_CODE, &http_code);
    curl_mime_free(mime);
    if (res == CURLE_OK && http_code == 200)
    {
        try
        {
            out_json = nlohmann::json::parse(response_str);
            return true;
        }
        catch (const nlohmann::json::parse_error &e)
        {
            RCLCPP_WARN(this->get_logger(), "JSON parse error: %s", e.what());
            return false;
        }
    }
    else
    {
        RCLCPP_WARN(this->get_logger(), "HTTP request failed: %s, HTTP code: %ld", curl_easy_strerror(res), http_code);
        return false;
    }
}

bool SemanticMapperNode::compute_median_depth(const cv::Mat &depth, double x1, double y1, double x2, double y2, float &median_z) const
{
    double bw = x2 - x1;
    double bh = y2 - y1;
    int cx1, cy1, cx2, cy2;
    cx1 = std::clamp(static_cast<int>(x1 + 0.25 * bw), 0, depth.cols);
    cy1 = std::clamp(static_cast<int>(y1 + 0.25 * bh), 0, depth.rows);
    cx2 = std::clamp(static_cast<int>(x2 - 0.25 * bw), 0, depth.cols);
    cy2 = std::clamp(static_cast<int>(y2 - 0.25 * bh), 0, depth.rows);
    if (cx2 <= cx1 || cy2 <= cy1)
    {
        return false;
    }
    std::vector<float> valid_depths;
    valid_depths.reserve((cx2 - cx1) * (cy2 - cy1));
    for (int r = cy1; r < cy2; r++)
    {
        for (int c = cx1; c < cx2; c++)
        {
            float d = depth.at<float>(r, c);
            if (std::isfinite(d) && d > 0.2 && d < 5.5)
            {
                valid_depths.push_back(d);
            }
        }
    }
    if (valid_depths.size() < 10)
    {
        return false;
    }
    std::nth_element(valid_depths.begin(), valid_depths.begin() + valid_depths.size() / 2, valid_depths.end());
    median_z = valid_depths[valid_depths.size() / 2];
    return true;
}

bool SemanticMapperNode::is_occluded_by_wall(double x0, double y0, double x1, double y1) const
{
    if (!latest_map_)
    {
        return false;
    }
    const auto &map = latest_map_;
    double map_res = map->info.resolution;
    double map_origin_x = map->info.origin.position.x;
    double map_origin_y = map->info.origin.position.y;
    int map_width = map->info.width;
    int map_height = map->info.height;
    double dist = std::hypot(x1 - x0, y1 - y0);
    if (dist < 0.6)
    {
        return false;
    }
    int steps = std::max(4, static_cast<int>(dist / (map_res * 0.5)));
    int consec_occ = 0;
    for (int k = static_cast<int>(steps * 0.15); k < static_cast<int>(steps * 0.82); k++)
    {
        double t = static_cast<double>(k) / steps;
        double wx = x0 + t * (x1 - x0);
        double wy = y0 + t * (y1 - y0);
        int gx = static_cast<int>((wx - map_origin_x) / map_res);
        int gy = static_cast<int>((wy - map_origin_y) / map_res);
        if (0 <= gx && gx < map_width && 0 <= gy && gy < map_height)
        {
            int idx = gy * map_width + gx;
            int8_t occ = map->data[idx];
            if (occ > 50)
            {
                consec_occ++;
                if (consec_occ >= 2)
                {
                    return true;
                }
            }
            else
            {
                consec_occ = 0;
            }
        }
    }
    return false;
}

void SemanticMapperNode::update_scene_graph(const std::string &label, const geometry_msgs::msg::Point &pt, double score)
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    double best_dist = merge_distance_;
    auto best_obj = objects_.end();
    for (auto it = objects_.begin(); it != objects_.end(); it++)
    {
        if (it->label != label)
        {
            continue;
        }
        double dist = std::hypot(it->position.x - pt.x, it->position.y - pt.y);
        if (dist < best_dist)
        {
            best_dist = dist;
            best_obj = it;
        }
    }
    if (best_obj != objects_.end())
    {
        int n = best_obj->count;
        best_obj->position.x = (best_obj->position.x * n + pt.x) / (n + 1);
        best_obj->position.y = (best_obj->position.y * n + pt.y) / (n + 1);
        best_obj->position.z = (best_obj->position.z * n + pt.z) / (n + 1);
        best_obj->score = std::max(best_obj->score, score);
        best_obj->count++;
    }
    else
    {
        vln_interfaces::msg::SemanticObject new_obj;
        new_obj.id = next_id_++;
        new_obj.label = label;
        new_obj.position.x = std::round(pt.x * 1000.0) / 1000.0;
        new_obj.position.y = std::round(pt.y * 1000.0) / 1000.0;
        new_obj.position.z = std::round(pt.z * 1000.0) / 1000.0;
        new_obj.score = std::round(score * 1000.0) / 1000.0;
        new_obj.count = 1;
        objects_.push_back(new_obj);
    }
}

void SemanticMapperNode::publish_outputs()
{
    std::vector<vln_interfaces::msg::SemanticObject> objects_copy;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        objects_copy = objects_;
    }
    if (objects_copy.empty())
    {
        return;
    }
    vln_interfaces::msg::SemanticSceneGraph graph_msg;
    graph_msg.objects = objects_copy;
    graph_msg.header.stamp = this->now();
    graph_msg.header.frame_id = map_frame_;
    graph_pub_->publish(graph_msg);
    visualization_msgs::msg::MarkerArray ma;
    rclcpp::Time stamp = this->now();
    for (const auto &obj : objects_copy)
    {
        auto cube = visualization_msgs::msg::Marker();
        cube.header.frame_id = map_frame_;
        cube.header.stamp = stamp;
        cube.ns = "semantic_boxes";
        cube.id = obj.id;
        cube.type = visualization_msgs::msg::Marker::CUBE;
        cube.action = visualization_msgs::msg::Marker::ADD;
        cube.pose.position = obj.position;
        cube.pose.position.z = std::max(0.25, obj.position.z);
        cube.pose.orientation.w = 1.0;
        cube.scale.x = 0.45;
        cube.scale.y = 0.45;
        cube.scale.z = 0.45;
        cube.color.r = 0.1f;
        cube.color.g = 0.85f;
        cube.color.b = 0.3f;
        cube.color.a = 0.55f;
        ma.markers.push_back(cube);
        auto text = visualization_msgs::msg::Marker();
        text.header.frame_id = map_frame_;
        text.header.stamp = stamp;
        text.ns = "semantic_labels";
        text.id = obj.id + 10000;
        text.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        text.action = visualization_msgs::msg::Marker::ADD;
        text.pose.position = obj.position;
        text.pose.position.z = std::max(0.25, obj.position.z) + 0.45;
        text.scale.z = 0.28;
        text.color.r = 1.0f;
        text.color.g = 1.0f;
        text.color.b = 1.0f;
        text.color.a = 1.0f;
        text.text = obj.label + "_" + std::to_string(obj.id) + " (n=" + std::to_string(obj.count) + ")";
        ma.markers.push_back(text);
    }
    marker_pub_->publish(ma);
}

bool SemanticMapperNode::check_perception_health()
{
    CURL *hc = curl_easy_init();
    if (!hc)
    {
        return false;
    }
    std::string response_str;
    curl_easy_setopt(hc, CURLOPT_URL, health_url_.c_str());
    curl_easy_setopt(hc, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(hc, CURLOPT_WRITEDATA, &response_str);
    curl_easy_setopt(hc, CURLOPT_TIMEOUT_MS, 500L);
    CURLcode res = curl_easy_perform(hc);
    long http_code = 0;
    curl_easy_getinfo(hc, CURLINFO_RESPONSE_CODE, &http_code);
    curl_easy_cleanup(hc);
    if (res != CURLE_OK || http_code != 200)
    {
        if (health_state_ != HealthState::Offline)
        {
            std::string reason = (health_state_ == HealthState::Online) ? "Perception service disconnected" : "Perception service unavailable";
            RCLCPP_WARN(this->get_logger(), "%s: %s (HTTP %ld). Retrying /health every 3s...", reason.c_str(), curl_easy_strerror(res), http_code);
            health_state_ = HealthState::Offline;
        }
        return false;
    }
    try
    {
        auto j = nlohmann::json::parse(response_str);
        if (health_state_ == HealthState::Online)
        {
            return true;
        }
        bool trt_ready = j.value("trt_ready", false);
        std::string engine = j.value("engine_path", "");
        std::string tag = (health_state_ == HealthState::Offline) ? "recovered" : "healthy";
        if (auto_classes_ && j.contains("home_classes") && j["home_classes"].is_array())
        {
            std::string joined;
            int count = 0;
            for (const auto &cls : j["home_classes"])
            {
                if (cls.is_string())
                {
                    std::string cls_str = cls.get<std::string>();
                    if (!cls_str.empty())
                    {
                        if (joined.empty())
                        {
                            joined = cls_str;
                        }
                        else
                        {
                            joined += "," + cls_str;
                        }
                        count++;
                    }
                }
            }
            if (!joined.empty())
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                if (classes_.empty())
                {
                    classes_ = joined;
                }
            }
            RCLCPP_INFO(this->get_logger(), "Perception service %s: TRT ready=%s, engine=%s, classes nums=%d", tag.c_str(), trt_ready ? "true" : "false", engine.c_str(), count);
        }
        else
        {
            RCLCPP_INFO(this->get_logger(), "Perception service %s: TRT ready=%s, engine=%s (custom classes)", tag.c_str(), trt_ready ? "true" : "false", engine.c_str());
        }
        health_state_ = HealthState::Online;
        return true;
    }
    catch (const std::exception &e)
    {
        if (health_state_ != HealthState::Offline)
        {
            RCLCPP_WARN(this->get_logger(), "Failed to parse health response: %s", e.what());
            health_state_ = HealthState::Offline;
        }
        return false;
    }
}
