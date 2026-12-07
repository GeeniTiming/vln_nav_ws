#include <rclcpp/rclcpp.hpp>
#include "vln_semantic_mapper/semantic_mapper_node.hpp"


int main(int argc, char const *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<SemanticMapperNode>());
    rclcpp::shutdown();
    return 0;
}
