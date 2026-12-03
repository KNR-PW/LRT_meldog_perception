#include "meldog_perception/person_tracker_node.hpp"

#include <algorithm>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>

namespace meldog_perception {

    namespace {

        constexpr size_t kMaxRecentImages = 30;

        // person_detector publishes one hypothesis per detection.
        Detection fromMessage(const vision_msgs::msg::Detection2D& msg)
        {
            const auto& bbox = msg.bbox;
            Detection detection;
            detection.box = cv::Rect2f(static_cast<float>(bbox.center.position.x - bbox.size_x / 2.0),
                                       static_cast<float>(bbox.center.position.y - bbox.size_y / 2.0),
                                       static_cast<float>(bbox.size_x), static_cast<float>(bbox.size_y));
            detection.score = msg.results.empty() ? 0.0F : static_cast<float>(msg.results[0].hypothesis.score);
            return detection;
        }

        double toSeconds(const builtin_interfaces::msg::Time& stamp)
        {
            return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) * 1e-9;
        }

        cv::Scalar colorForId(int id)
        {
            cv::Mat3b hsv(1, 1, cv::Vec3b(static_cast<uchar>((id * 47) % 180), 220, 255));
            cv::Mat3b rgb;
            cv::cvtColor(hsv, rgb, cv::COLOR_HSV2RGB);
            const cv::Vec3b c = rgb(0, 0);
            return {static_cast<double>(c[0]), static_cast<double>(c[1]), static_cast<double>(c[2])};
        }
    }

    PersonTrackerNode::PersonTrackerNode(const rclcpp::NodeOptions& options)
        : Node("person_tracker", options)
    {
        tracking::TrackerConfig config;
        config.highThreshold = static_cast<float>(declare_parameter<double>("high_threshold", 0.5));
        config.matchThreshold = static_cast<float>(declare_parameter<double>("match_threshold", 0.8));
        config.lostTimeout = declare_parameter<double>("lost_timeout", 1.0);
        _tracker = tracking::ByteTracker(config);

        const bool publishDebugImage = declare_parameter<bool>("publish_debug_image", false);

        _tracksPub = create_publisher<vision_msgs::msg::Detection2DArray>("tracks", 10);
        _targetPub = create_publisher<vision_msgs::msg::Detection2DArray>("target", 10);
        _detectionsSub = create_subscription<vision_msgs::msg::Detection2DArray>("detections", 10,
            [this](vision_msgs::msg::Detection2DArray::ConstSharedPtr msg) { detectionsCallback(std::move(msg)); });

        if (publishDebugImage) {
            _debugImagePub = create_publisher<sensor_msgs::msg::Image>("tracks/image", rclcpp::SensorDataQoS());
            auto qos = rclcpp::SensorDataQoS();
            qos.keep_last(5);
            _imageSub = create_subscription<sensor_msgs::msg::Image>("image", qos,
                [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { imageCallback(std::move(msg)); });
        }

        RCLCPP_INFO(get_logger(), "Tracking people from '%s' (lost timeout %.1f s)",
                    _detectionsSub->get_topic_name(), config.lostTimeout);
    }

    void PersonTrackerNode::detectionsCallback(vision_msgs::msg::Detection2DArray::ConstSharedPtr msg)
    {
        std::vector<Detection> detections;
        detections.reserve(msg->detections.size());
        // Index of the detection target_identifier marked as the target in this frame (if any).
        // detections keeps the order of msg->detections, so it is the same index for the tracker.
        std::optional<std::size_t> targetDetection;
        for (std::size_t i = 0; i < msg->detections.size(); ++i)
        {
            const auto& detection = msg->detections[i];

            detections.push_back(fromMessage(detection));

            if (detection.id == "target") {
                targetDetection = i;
            }
        }

        const auto& tracks = _tracker.update(detections, toSeconds(msg->header.stamp));

        // Every track remembers which detection it was matched to (detectionIndex), so the marked
        // detection leads to its track. Its ID is stable, unlike the detection index, and becomes the target.
        // Without a mark (ReID unsure this frame) the target stays on the same track.
        if (targetDetection) {
            const auto it = std::find_if(tracks.begin(), tracks.end(), [&targetDetection](const tracking::Track& track) {
                return track.detectionIndex == static_cast<int>(*targetDetection);
            });

            // Not found: the detection started a new track, which the tracker confirms only in the next frame.
            if (it != tracks.end() && _targetId != it->id) {
                if (_targetId) {
                    RCLCPP_INFO(get_logger(), "Target switched #%d -> #%d", *_targetId, it->id);
                } else {
                    RCLCPP_INFO(get_logger(), "Target acquired #%d", it->id);
                }
                _targetId = it->id;
            }
        }

        for (const auto& event : _tracker.events()) {
            const bool entered = event.type == tracking::TrackEvent::Type::Entered;
            RCLCPP_INFO(get_logger(), "Person %d %s (%zu visible, %zu lost)", event.id,
                        entered ? "entered" : "left", tracks.size(), _tracker.lostCount());

            // Left = hidden longer than lost_timeout and removed; a shorter occlusion keeps the same ID.
            if (!entered && _targetId == event.id) {
                RCLCPP_INFO(get_logger(), "Target #%d lost", event.id);
                _targetId.reset();
            }
        }

        vision_msgs::msg::Detection2DArray array;
        array.header = msg->header;
        array.detections.reserve(tracks.size());
        for (const auto& track : tracks) {
            vision_msgs::msg::Detection2D out;
            out.header = msg->header;
            out.id = std::to_string(track.id);
            out.bbox.center.position.x = track.box.x + track.box.width / 2.0;
            out.bbox.center.position.y = track.box.y + track.box.height / 2.0;
            out.bbox.size_x = track.box.width;
            out.bbox.size_y = track.box.height;

            vision_msgs::msg::ObjectHypothesisWithPose hypothesis;
            hypothesis.hypothesis.class_id = "0";   // person
            hypothesis.hypothesis.score = track.score;
            out.results.push_back(hypothesis);

            array.detections.push_back(std::move(out));
        }
        _tracksPub->publish(array);

        // Target: one detection while its track is visible, empty while it is hidden or there is no target.
        // array.detections was built from tracks in the same order, so index k matches.
        vision_msgs::msg::Detection2DArray target;
        target.header = msg->header;
        for (std::size_t k = 0; k < tracks.size(); ++k) {
            if (_targetId == tracks[k].id) {
                target.detections.push_back(array.detections[k]);
                break;
            }
        }
        _targetPub->publish(target);

        if (_debugImagePub && _debugImagePub->get_subscription_count() > 0) {
            publishDebugImage(msg->header, tracks);
        }
    }

    void PersonTrackerNode::imageCallback(sensor_msgs::msg::Image::ConstSharedPtr msg)
    {
        _recentImages.push_back(std::move(msg));
        while (_recentImages.size() > kMaxRecentImages) {
            _recentImages.pop_front();
        }
    }

    void PersonTrackerNode::publishDebugImage(const std_msgs::msg::Header& header,
                                              const std::vector<tracking::Track>& tracks)
    {
        sensor_msgs::msg::Image::ConstSharedPtr image;
        for (auto it = _recentImages.rbegin(); it != _recentImages.rend(); ++it) {
            if ((*it)->header.stamp == header.stamp) {
                image = *it;
                break;
            }
        }
        if (!image) {
            return;     // the frame has not arrived (or was dropped); skip this debug image
        }

        cv_bridge::CvImageConstPtr rgb;
        try {
            rgb = cv_bridge::toCvShare(image, sensor_msgs::image_encodings::RGB8);
        } catch (const cv_bridge::Exception& e) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Cannot convert '%s' image: %s",
                                 image->encoding.c_str(), e.what());
            return;
        }

        cv_bridge::CvImage debug(header, sensor_msgs::image_encodings::RGB8, rgb->image.clone());
        for (const auto& track : tracks) {
            const cv::Scalar color = colorForId(track.id);
            cv::rectangle(debug.image, track.box, color, 2);

            // Where the person will be in 0.5 s at the current velocity.
            const cv::Point2f center(track.box.x + track.box.width / 2.0F, track.box.y + track.box.height / 2.0F);
            cv::arrowedLine(debug.image, center, center + track.velocity * 0.5F, color, 2);

            const std::string label = cv::format("#%d %.2f", track.id, track.score);
            cv::putText(debug.image, label, track.box.tl() + cv::Point2f(2.0F, 16.0F),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
        }
        _debugImagePub->publish(*debug.toImageMsg());
    }
}

RCLCPP_COMPONENTS_REGISTER_NODE(meldog_perception::PersonTrackerNode)
