/* =========================================================================
    flight_hud_display.hpp, RViz display that writes the speed of the UAV
    over the 3D view

    1. FlightHudDisplay
       - Current speed and velocity, the speed curve of the last seconds and
         the status lines of coverage_viz_node in one panel in the corner
       - The panel stays in place and readable whatever the camera does
       - Loaded by RViz as coverage_path_planning/FlightHud
   ========================================================================= */
#pragma once

#include <array>
#include <deque>
#include <mutex>
#include <utility>
#include <QString>
#include <OgreTexture.h>
#include <OgreMaterial.h>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <rviz_common/display.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <rviz_common/properties/ros_topic_property.hpp>

class QPainter;

namespace Ogre {
class Overlay;
class PanelOverlayElement;
}  // namespace Ogre

namespace coverage_path_planning {

/* =========================================================================
    FlightHudDisplay, speed and progress of the flight as an overlay

    - coverage_viz_node produces both topics
    - Callbacks and drawing run in the RViz thread, a mutex guards the values
      in case RViz spins its node elsewhere
   ========================================================================= */
class FlightHudDisplay : public rviz_common::Display {
    Q_OBJECT

public:
    // Construction
    FlightHudDisplay();
    ~FlightHudDisplay() override;

    // Main API
    void update(float wall_dt, float ros_dt) override;
    void reset() override;

protected:
    void onInitialize() override;
    void onEnable() override;
    void onDisable() override;

private Q_SLOTS:
    void subscribe();

private:
    // Internal helpers
    void unsubscribe();
    void velocity_callback(const geometry_msgs::msg::TwistStamped& msg);
    void status_callback(const std_msgs::msg::String& msg);
    double screenScale() const;
    void resizeTexture(int width, int height);
    void draw();
    void drawSpeed(QPainter& painter) const;
    void drawCurve(QPainter& painter) const;
    void drawStatus(QPainter& painter) const;

    // Properties
    rviz_common::properties::RosTopicProperty* velocity_topic_ = nullptr;
    rviz_common::properties::RosTopicProperty* status_topic_ = nullptr;

    // State
    std::mutex mtx_;
    double speed_ = 0.0;
    double top_speed_ = 0.0;                    // highest speed since the last reset
    std::array<double, 3> velocity_{0.0, 0.0, 0.0};
    double drawn_at_ = 0.0;                     // steady clock of the last drawing, seconds
    std::deque<std::pair<double, double>> curve_;
    QString status_;
    bool dirty_ = true;

    // Overlay
    Ogre::Overlay* overlay_ = nullptr;
    Ogre::PanelOverlayElement* panel_ = nullptr;
    Ogre::MaterialPtr material_;
    Ogre::TexturePtr texture_;
    rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr velocity_sub_ = nullptr;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr status_sub_ = nullptr;
};

}  // namespace coverage_path_planning
