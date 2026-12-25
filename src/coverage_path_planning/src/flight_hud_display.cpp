/* =========================================================================
    flight_hud_display.cpp, panel painted with Qt and shown as an overlay

    1. FlightHudDisplay::onInitialize
       - Creates the overlay, its panel and an unlit clear material

    2. FlightHudDisplay::draw
       - Paints into an image at the scale of the screen, then copies it into
         the texture of the panel, at most X times per second

    3. Speed, curve and status
       - The curve covers the last seconds, its dashed line is the highest
         speed so far
       - A status line is a label and a value split by a tab
   ========================================================================= */
#include "coverage_path_planning/flight_hud_display.hpp"

#include <cmath>
#include <QFont>
#include <chrono>
#include <memory>
#include <string>
#include <QImage>
#include <QWidget>
#include <QPainter>
#include <algorithm>
#include <QStringList>
#include <QPainterPath>
#include <OgreTechnique.h>
#include <QLinearGradient>
#include <OgreTextureManager.h>
#include <OgreMaterialManager.h>
#include <Overlay/OgreOverlay.h>
#include <OgreHardwarePixelBuffer.h>
#include <Overlay/OgreOverlayManager.h>
#include <Overlay/OgreOverlayContainer.h>
#include <rviz_common/display_context.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rviz_rendering/render_system.hpp>
#include <Overlay/OgrePanelOverlayElement.h>
#include <rviz_common/window_manager_interface.hpp>

namespace coverage_path_planning {

namespace {

namespace hud {
// === Layout in pixels of a plain screen ===
constexpr int WIDTH = 300;
constexpr int HEIGHT = 301;
constexpr int MARGIN = 14;                      // gap to the corner of the view
constexpr int PADDING = 16;
constexpr int AXIS_WIDTH = 74;                  // column of the three velocity components
constexpr int AXIS_TOP = 28;
constexpr int AXIS_LINE = 16;
constexpr int CURVE_TOP = 86;
constexpr int CURVE_HEIGHT = 58;
constexpr int STATUS_TOP = 172;
constexpr int STATUS_LINE = 19;

// === Timing ===
constexpr double CURVE_TIME = 20.0;             // seconds of the curve
constexpr double DRAW_PERIOD = 1.0 / 30.0;

// === Curve ===
constexpr double MIN_TOP_SPEED = 1.0;           // metre per second, smallest full scale
constexpr double HEADROOM = 1.15;               // full scale over the highest speed
constexpr double ZERO_SPEED = 0.005;            // shown as zero, without a sign

// === Colours ===
const QColor PANEL(9, 16, 34, 215);
const QColor BORDER(120, 150, 205, 70);
const QColor LABEL(150, 168, 198);
const QColor VALUE(240, 245, 252);
const QColor CURVE(64, 196, 226);
}  // namespace hud


QFont makeFont(int pixels, QFont::Weight weight)
{
    QFont font("Noto Sans");
    font.setStyleHint(QFont::SansSerif);
    font.setPixelSize(pixels);
    font.setWeight(weight);
    return font;
}

double steadyTime()
{
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace


FlightHudDisplay::FlightHudDisplay()
{
    velocity_topic_ = new rviz_common::properties::RosTopicProperty(
        "Velocity Topic", "/coverage/velocity", "geometry_msgs/msg/TwistStamped",
        "Velocity of the UAV", this, SLOT(subscribe()));
    status_topic_ = new rviz_common::properties::RosTopicProperty(
        "Status Topic", "/coverage/status", "std_msgs/msg/String",
        "Lines of label, tab and value", this, SLOT(subscribe()));
}


FlightHudDisplay::~FlightHudDisplay()
{
    unsubscribe();
    if (!overlay_)
        return;
    Ogre::OverlayManager& manager = Ogre::OverlayManager::getSingleton();
    overlay_->hide();
    overlay_->remove2D(panel_);
    manager.destroyOverlayElement(panel_);
    manager.destroy(overlay_);
    if (texture_)
        Ogre::TextureManager::getSingleton().remove(texture_);
    Ogre::MaterialManager::getSingleton().remove(material_);
}


void FlightHudDisplay::onInitialize()
{
    rviz_common::Display::onInitialize();
    velocity_topic_->initialize(context_->getRosNodeAbstraction());
    status_topic_->initialize(context_->getRosNodeAbstraction());
    rviz_rendering::RenderSystem::get()->prepareOverlays(scene_manager_);

    // Create one panel with its own name per display
    static int count = 0;
    const std::string name = "flight_hud_" + std::to_string(count++);
    Ogre::OverlayManager& manager = Ogre::OverlayManager::getSingleton();
    material_ = Ogre::MaterialManager::getSingleton().create(
        name + "_material", Ogre::ResourceGroupManager::DEFAULT_RESOURCE_GROUP_NAME);
    Ogre::Pass* pass = material_->getTechnique(0)->getPass(0);
    pass->setSceneBlending(Ogre::SBT_TRANSPARENT_ALPHA);
    pass->setLightingEnabled(false);
    pass->setDepthCheckEnabled(false);
    pass->setDepthWriteEnabled(false);
    panel_ = static_cast<Ogre::PanelOverlayElement*>(
        manager.createOverlayElement("Panel", name + "_panel"));
    panel_->setMetricsMode(Ogre::GMM_PIXELS);
    panel_->setMaterialName(material_->getName());
    overlay_ = manager.create(name);
    overlay_->add2D(panel_);
}


void FlightHudDisplay::onEnable()
{
    subscribe();
    overlay_->show();
}


void FlightHudDisplay::onDisable()
{
    unsubscribe();
    overlay_->hide();
}


void FlightHudDisplay::reset()
{
    rviz_common::Display::reset();
    std::lock_guard<std::mutex> lock(mtx_);
    curve_.clear();
    speed_ = 0.0;
    top_speed_ = 0.0;
    velocity_ = {0.0, 0.0, 0.0};
    dirty_ = true;
}


void FlightHudDisplay::subscribe()
{
    if (!isEnabled())
        return;
    unsubscribe();
    const auto node = context_->getRosNodeAbstraction().lock();
    if (!node)
        return;
    velocity_sub_ = node->get_raw_node()->create_subscription<geometry_msgs::msg::TwistStamped>(
        velocity_topic_->getTopicStd(), rclcpp::QoS(10),
        [this](const geometry_msgs::msg::TwistStamped& msg) { velocity_callback(msg); });
    status_sub_ = node->get_raw_node()->create_subscription<std_msgs::msg::String>(
        status_topic_->getTopicStd(), rclcpp::QoS(1).transient_local(),
        [this](const std_msgs::msg::String& msg) { status_callback(msg); });
}


void FlightHudDisplay::unsubscribe()
{
    velocity_sub_.reset();
    status_sub_.reset();
}


void FlightHudDisplay::velocity_callback(const geometry_msgs::msg::TwistStamped& msg)
{
    const auto& v = msg.twist.linear;
    std::lock_guard<std::mutex> lock(mtx_);
    speed_ = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    top_speed_ = std::max(top_speed_, speed_);
    velocity_ = {v.x, v.y, v.z};
    curve_.emplace_back(steadyTime(), speed_);
    dirty_ = true;
}


void FlightHudDisplay::status_callback(const std_msgs::msg::String& msg)
{
    std::lock_guard<std::mutex> lock(mtx_);
    status_ = QString::fromStdString(msg.data);
    dirty_ = true;
}


void FlightHudDisplay::update(float wall_dt, float ros_dt)
{
    (void)wall_dt;
    (void)ros_dt;
    const double now = steadyTime();
    {
        // Drop the part of the curve that left the window
        std::lock_guard<std::mutex> lock(mtx_);
        while (curve_.size() > 1 && curve_[1].first < now - hud::CURVE_TIME)
            curve_.pop_front();
        if (!dirty_ || now - drawn_at_ < hud::DRAW_PERIOD)
            return;
        dirty_ = false;
        drawn_at_ = now;
    }
    draw();
}


double FlightHudDisplay::screenScale() const
{
    // Follow the font size of the desktop, so the panel stays readable on a dense screen
    const QWidget* window = context_->getWindowManager()
                                ? context_->getWindowManager()->getParentWindow() : nullptr;
    if (!window)
        return 1.0;
    return std::max(1.0, window->devicePixelRatioF() * window->logicalDpiX() / 96.0);
}


void FlightHudDisplay::resizeTexture(int width, int height)
{
    if (texture_ && int(texture_->getWidth()) == width && int(texture_->getHeight()) == height)
        return;
    Ogre::Pass* pass = material_->getTechnique(0)->getPass(0);
    if (texture_) {
        pass->removeAllTextureUnitStates();
        Ogre::TextureManager::getSingleton().remove(texture_);
    }
    texture_ = Ogre::TextureManager::getSingleton().createManual(
        material_->getName() + "_texture",
        Ogre::ResourceGroupManager::DEFAULT_RESOURCE_GROUP_NAME, Ogre::TEX_TYPE_2D, uint32_t(width),
        uint32_t(height), 0, Ogre::PF_A8R8G8B8, Ogre::TU_DEFAULT);
    pass->createTextureUnitState(texture_->getName());

    // Give the panel its texture corners again, it had none while the material had no texture
    panel_->setUV(0.0f, 0.0f, 1.0f, 1.0f);
    panel_->setDimensions(width, height);
}


void FlightHudDisplay::draw()
{
    const double scale = screenScale();
    const int width = int(std::lround(hud::WIDTH * scale));
    const int height = int(std::lround(hud::HEIGHT * scale));
    QImage image(width, height, QImage::Format_ARGB32_Premultiplied);
    image.fill(Qt::transparent);
    {
        // Paint the frame and the three parts in pixels of a plain screen
        QPainter painter(&image);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.scale(scale, scale);
        painter.setPen(QPen(hud::BORDER, 1.0));
        painter.setBrush(hud::PANEL);
        painter.drawRoundedRect(QRectF(0.5, 0.5, hud::WIDTH - 1.0, hud::HEIGHT - 1.0), 10.0, 10.0);
        std::lock_guard<std::mutex> lock(mtx_);
        drawSpeed(painter);
        drawCurve(painter);
        drawStatus(painter);
    }

    // Copy the image into the texture
    resizeTexture(width, height);
    panel_->setPosition(hud::MARGIN * scale, hud::MARGIN * scale);
    const QImage plain = image.convertToFormat(QImage::Format_ARGB32);
    texture_->getBuffer()->blitFromMemory(
        Ogre::PixelBox(uint32_t(width), uint32_t(height), 1, Ogre::PF_A8R8G8B8,
                       const_cast<uint8_t*>(plain.constBits())));
}


void FlightHudDisplay::drawSpeed(QPainter& painter) const
{
    painter.setFont(makeFont(11, QFont::DemiBold));
    painter.setPen(hud::LABEL);
    painter.drawText(QRectF(hud::PADDING, 12, 200, 16), Qt::AlignLeft | Qt::AlignVCenter, "SPEED");
    const QString number = QString::number(speed_, 'f', 2);
    painter.setFont(makeFont(42, QFont::DemiBold));
    painter.setPen(hud::VALUE);
    const QRectF line(hud::PADDING, 26, hud::WIDTH - 2 * hud::PADDING, 52);
    painter.drawText(line, Qt::AlignLeft | Qt::AlignVCenter, number);
    const int advance = painter.fontMetrics().horizontalAdvance(number);
    painter.setFont(makeFont(17, QFont::Normal));
    painter.setPen(hud::LABEL);
    painter.drawText(line.adjusted(advance + 8, 10, 0, 0), Qt::AlignLeft | Qt::AlignVCenter, "m/s");

    // List the three components next to the speed
    const char* names[3] = {"vx", "vy", "vz"};
    for (int a = 0; a < 3; ++a) {
        const QRectF row(hud::WIDTH - hud::PADDING - hud::AXIS_WIDTH,
                         hud::AXIS_TOP + a * hud::AXIS_LINE, hud::AXIS_WIDTH, hud::AXIS_LINE);
        painter.setFont(makeFont(11, QFont::Normal));
        painter.setPen(hud::LABEL);
        painter.drawText(row, Qt::AlignLeft | Qt::AlignVCenter, names[a]);
        painter.setFont(makeFont(12, QFont::DemiBold));
        painter.setPen(hud::VALUE);
        const double value = velocity_[size_t(a)];
        painter.drawText(row, Qt::AlignRight | Qt::AlignVCenter,
                         QString::number(std::fabs(value) < hud::ZERO_SPEED ? 0.0 : value, 'f', 2));
    }
}


void FlightHudDisplay::drawCurve(QPainter& painter) const
{
    const QRectF area(hud::PADDING, hud::CURVE_TOP, hud::WIDTH - 2 * hud::PADDING,
                      hud::CURVE_HEIGHT);
    const double full = hud::HEADROOM * std::max(hud::MIN_TOP_SPEED, top_speed_);
    const auto toX = [&](double t) {
        return area.right() - (drawn_at_ - t) / hud::CURVE_TIME * area.width();
    };
    const auto toY = [&](double v) { return area.bottom() - v / full * area.height(); };

    // Mark zero and the highest speed so far
    painter.setPen(QPen(hud::BORDER, 1.0));
    painter.drawLine(area.bottomLeft(), area.bottomRight());
    painter.setPen(QPen(hud::BORDER, 1.0, Qt::DashLine));
    painter.drawLine(QPointF(area.left(), toY(top_speed_)), QPointF(area.right(), toY(top_speed_)));
    if (curve_.size() > 1) {
        QPainterPath line;
        line.moveTo(toX(curve_.front().first), toY(curve_.front().second));
        for (const std::pair<double, double>& p : curve_)
            line.lineTo(toX(p.first), toY(p.second));
        QPainterPath fill = line;
        fill.lineTo(toX(curve_.back().first), area.bottom());
        fill.lineTo(toX(curve_.front().first), area.bottom());
        fill.closeSubpath();
        QLinearGradient shade(area.topLeft(), area.bottomLeft());
        QColor top = hud::CURVE;
        top.setAlpha(120);
        QColor bottom = hud::CURVE;
        bottom.setAlpha(10);
        shade.setColorAt(0.0, top);
        shade.setColorAt(1.0, bottom);
        painter.save();
        painter.setClipRect(area.adjusted(0, -2, 0, 0));
        painter.fillPath(fill, shade);
        painter.setBrush(Qt::NoBrush);
        painter.setPen(QPen(hud::CURVE, 1.8, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        painter.drawPath(line);
        painter.restore();
    }

    // Name the scale and the time window
    painter.setFont(makeFont(10, QFont::Normal));
    painter.setPen(hud::LABEL);
    painter.drawText(QRectF(area.left(), area.bottom() + 3, area.width(), 14),
                     Qt::AlignLeft | Qt::AlignTop, QString("last %1 s").arg(int(hud::CURVE_TIME)));
    painter.drawText(QRectF(area.left(), area.bottom() + 3, area.width(), 14),
                     Qt::AlignRight | Qt::AlignTop,
                     QString("max %1 m/s").arg(top_speed_, 0, 'f', 2));
}


void FlightHudDisplay::drawStatus(QPainter& painter) const
{
    const QStringList lines = status_.split('\n', Qt::SkipEmptyParts);
    double y = hud::STATUS_TOP;
    for (const QString& line : lines) {
        const QRectF row(hud::PADDING, y, hud::WIDTH - 2 * hud::PADDING, hud::STATUS_LINE);
        painter.setFont(makeFont(12, QFont::Normal));
        painter.setPen(hud::LABEL);
        painter.drawText(row, Qt::AlignLeft | Qt::AlignVCenter, line.section('\t', 0, 0));
        painter.setFont(makeFont(13, QFont::DemiBold));
        painter.setPen(hud::VALUE);
        painter.drawText(row, Qt::AlignRight | Qt::AlignVCenter, line.section('\t', 1));
        y += hud::STATUS_LINE;
    }
}

}  // namespace coverage_path_planning

PLUGINLIB_EXPORT_CLASS(coverage_path_planning::FlightHudDisplay, rviz_common::Display)
