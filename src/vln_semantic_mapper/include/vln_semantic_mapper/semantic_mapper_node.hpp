#pragma once
#include <rclcpp/rclcpp.hpp>
#include <vln_interfaces/msg/semantic_scene_graph.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <tf2_ros/transform_listener.h>
#include <atomic>
#include <chrono>
#include <string>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.hpp>
#include <cmath>
#include <curl/curl.h>
#include <algorithm>
#include <nlohmann/json.hpp>
#include <vector>
#include <mutex>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <vln_interfaces/srv/set_vocab.hpp>

class SemanticMapperNode : public rclcpp::Node
{
public:
    SemanticMapperNode();
    ~SemanticMapperNode();

private:
    using SyncPolicy = message_filters::sync_policies::ApproximateTime<sensor_msgs::msg::Image, sensor_msgs::msg::Image>;
    void info_cb(const sensor_msgs::msg::CameraInfo::ConstSharedPtr &msg);
    void rgbd_cb(const sensor_msgs::msg::Image::ConstSharedPtr &rgb_msg, const sensor_msgs::msg::Image::ConstSharedPtr &depth_msg);
    bool call_detect_api(const cv::Mat &bgr, nlohmann::json &out_json);
    bool compute_median_depth(const cv::Mat &depth, double x1, double y1, double x2, double y2, float &median_z) const;
    bool is_occluded_by_wall(double x0, double y0, double x1, double y1) const;
    void update_scene_graph(const std::string & label, const geometry_msgs::msg::Point & pt, double score);
    void publish_outputs();
    bool check_perception_health();
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
    double fx_, fy_, cx_, cy_;
    bool has_camera_info_;
    message_filters::Subscriber<sensor_msgs::msg::Image> rgb_sub_;
    message_filters::Subscriber<sensor_msgs::msg::Image> depth_sub_;
    std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;
    tf2_ros::Buffer::SharedPtr tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
    std::string detect_url_;
    std::string classes_;
    double conf_;
    double process_interval_;
    double merge_distance_;
    std::chrono::steady_clock::time_point last_process_time_;
    std::atomic<bool> busy_;
    CURL *curl_;
    std::mutex state_mutex_;
    std::vector<vln_interfaces::msg::SemanticObject> objects_;
    int32_t next_id_;
    nav_msgs::msg::OccupancyGrid::ConstSharedPtr latest_map_;
    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
    rclcpp::Publisher<vln_interfaces::msg::SemanticSceneGraph>::SharedPtr graph_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_srv_;
    rclcpp::Service<vln_interfaces::srv::SetVocab>::SharedPtr set_vocab_srv_;
    std::string health_url_;
    bool auto_classes_;
    enum class HealthState { Unknown, Online, Offline};
    HealthState health_state_;
    rclcpp::TimerBase::SharedPtr health_timer_;
    std::string rgb_topic_, depth_topic_, camera_info_topic_, map_topic_, map_frame_;
};