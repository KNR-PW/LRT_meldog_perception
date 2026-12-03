#include <algorithm>
#include <stdexcept>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <rclcpp_components/register_node_macro.hpp>

#include "meldog_perception/target_identifier_node.hpp"

namespace meldog_perception {

    constexpr size_t kMaxRecentImages = 30;

    TargetIdentifierNode::TargetIdentifierNode(const rclcpp::NodeOptions& options) 
        : Node("target_identifier", options) 
    {
        const auto modelPath = declare_parameter<std::string>("model_path", "");
        const auto imageTopic = declare_parameter<std::string>("image_topic", "/camera/camera/color/image_raw");
        const auto matchThreshold = declare_parameter<double>("matchThreshold", 0.6);

        _reidEncoder = std::make_unique<ReidEncoder>(modelPath, ReidConfig{});

        TargetConfig targetConfig{matchThreshold};

        _targetIdentifier = std::make_unique<TargetIdentifier>(targetConfig);

        _identifiedPub = create_publisher<vision_msgs::msg::Detection2DArray>("detections/identified", 10);

        auto qos = rclcpp::SensorDataQoS();
        qos.keep_last(5);
        _imageSub = create_subscription<sensor_msgs::msg::Image>("image", qos,
                [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { imageCallback(std::move(msg)); });

        _detectionsSub = this->create_subscription<vision_msgs::msg::Detection2DArray>("detections", rclcpp::SensorDataQoS(),
            [this](const vision_msgs::msg::Detection2DArray& msg) { detectionCallback(msg); });
    }

    void TargetIdentifierNode::detectionCallback(const vision_msgs::msg::Detection2DArray& msg)
    {
        auto it = std::find_if(_recentImages.begin(), _recentImages.end(),
            [&msg](const sensor_msgs::msg::Image::ConstSharedPtr& x) { return x->header.stamp == msg.header.stamp;});

        if (it == _recentImages.end()) {
            RCLCPP_WARN(this->get_logger(), "[TargetIdentifierNode] No image with stamp %d.%09u for the detections, skipping ReID",
                        msg.header.stamp.sec, msg.header.stamp.nanosec);
            _identifiedPub->publish(msg);   // person_tracker still needs every frame, just without a target
            return;
        }

        cv_bridge::CvImageConstPtr cvImage;
        try {
            cvImage = cv_bridge::toCvShare(*it, "rgb8");
        } catch (const cv_bridge::Exception& e) {
            RCLCPP_WARN(this->get_logger(), "[TargetIdentifierNode] Cannot convert '%s' image: %s", (*it)->encoding.c_str(), e.what());
            _identifiedPub->publish(msg);
            return;
        }
        const cv::Mat& rgbImage = cvImage->image;

        std::vector<cv::Rect2f> bboxs;
        bboxs.reserve(msg.detections.size());

        for (const auto& detection : msg.detections) {
            const auto& bbox = detection.bbox;
            bboxs.emplace_back(static_cast<float>(bbox.center.position.x - bbox.size_x / 2.0),
                               static_cast<float>(bbox.center.position.y - bbox.size_y / 2.0),
                               static_cast<float>(bbox.size_x), static_cast<float>(bbox.size_y));
        }

        std::vector<std::vector<float>> embeddings;
        try {
            embeddings = _reidEncoder->encode(rgbImage, cv::Mat(), bboxs);
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "[TargetIdentifierNode] ReID failed: %s", e.what());
            _identifiedPub->publish(msg);
            return;
        }

        if (!_targetIdentifier->isInitialized()) {
            RCLCPP_INFO(this->get_logger(), "[TargetIdentifierNode] Identifier node not initialized, setting first embedding as a target");
        }

        auto targetId = _targetIdentifier->update(embeddings);
        
        if (!targetId) {
            RCLCPP_WARN(this->get_logger(), "[TargetIdentifierNode] couldn't reID target");
            _identifiedPub->publish(msg);
            return;
        }

        // bboxs (and so embeddings) follow msg.detections 1:1, so targetId indexes msg.detections directly
        vision_msgs::msg::Detection2DArray identified = msg;
        identified.detections[*targetId].id = "target";

        _identifiedPub->publish(identified);
    }

    void TargetIdentifierNode::imageCallback(sensor_msgs::msg::Image::ConstSharedPtr msg)
    {
        _recentImages.push_back(std::move(msg));
        while (_recentImages.size() > kMaxRecentImages) {
            _recentImages.pop_front();
        }
    }
}

RCLCPP_COMPONENTS_REGISTER_NODE(meldog_perception::TargetIdentifierNode)
