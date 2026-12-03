#pragma once 

#include <memory>
#include <deque>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include "meldog_perception/reid_encoder.hpp"
#include "meldog_perception/target_identifier.hpp"

namespace meldog_perception {

    class TargetIdentifierNode : public rclcpp::Node 
    {

    public:
        explicit TargetIdentifierNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    
    private:
        void detectionCallback(const vision_msgs::msg::Detection2DArray& msg);
        void imageCallback(sensor_msgs::msg::Image::ConstSharedPtr msg);

    private:
        std::unique_ptr<ReidEncoder> _reidEncoder;
        std::unique_ptr<TargetIdentifier> _targetIdentifier;

        rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr _detectionsSub;
        rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr _identifiedPub;

        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr _imageSub;
        std::deque<sensor_msgs::msg::Image::ConstSharedPtr> _recentImages;
    };
}
