#include <AccelStepper.h>
#include <micro_ros_arduino.h>
#include <rcl/rcl.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>
#include <std_msgs/msg/float32.h>

// Define stepper motor pins and interface
#define dirPin 13
#define stepPin 14
#define motorInterfaceType 1
#define microStep 32

// Create the stepper instance
AccelStepper stepper = AccelStepper(motorInterfaceType, stepPin, dirPin);

// Micro-ROS variables
rcl_subscription_t subscriber;
std_msgs__msg__Float32 speed_msg;
rclc_executor_t executor;
rclc_support_t support;
rcl_allocator_t allocator;
rcl_node_t node;

#ifndef PRINT_ROS_DOMAIN_ID
#define PRINT_ROS_DOMAIN_ID 91
#endif

float currentSpeed = 0.0;
bool rosReady = false;
bool supportReady = false, nodeReady = false, subscriptionReady = false, executorReady = false;
unsigned long lastAgentCheckMs = 0;
uint8_t agentPingFailures = 0;
constexpr unsigned long AGENT_CHECK_INTERVAL_MS = 500;
constexpr int AGENT_PING_TIMEOUT_MS = 50;
constexpr uint8_t MAX_AGENT_PING_FAILURES = 3;

void stopMotor() {
  currentSpeed = 0.0f;
  stepper.setSpeed(0.0f);
}

void destroyEntities() {
  stopMotor();
  if (supportReady)
    rmw_uros_set_context_entity_destroy_session_timeout(
        rcl_context_get_rmw_context(&support.context), 0);
  if (executorReady)
    rclc_executor_fini(&executor);
  if (subscriptionReady)
    rcl_subscription_fini(&subscriber, &node);
  if (nodeReady)
    rcl_node_fini(&node);
  if (supportReady)
    rclc_support_fini(&support);
  executorReady = subscriptionReady = nodeReady = supportReady = rosReady = false;
  agentPingFailures = 0;
}

void speed_callback(const void *msgin);

bool createEntities() {
  allocator = rcl_get_default_allocator();
  support = {};
  node = rcl_get_zero_initialized_node();
  subscriber = rcl_get_zero_initialized_subscription();
  executor = rclc_executor_get_zero_initialized_executor();
  rcl_init_options_t options = rcl_get_zero_initialized_init_options();
  if (rcl_init_options_init(&options, allocator) != RCL_RET_OK)
    return false;
  rcl_ret_t result = rcl_init_options_set_domain_id(&options, PRINT_ROS_DOMAIN_ID);
  if (result == RCL_RET_OK)
    result = rclc_support_init_with_options(&support, 0, NULL, &options, &allocator);
  rcl_init_options_fini(&options);
  if (result != RCL_RET_OK)
    return false;
  supportReady = true;
  if (rclc_node_init_default(&node, "stepper_controller_node", "", &support) != RCL_RET_OK)
    return false;
  nodeReady = true;
  rmw_qos_profile_t qos = rmw_qos_profile_default;
  qos.depth = 1;
  if (rclc_subscription_init(&subscriber, &node,
                             ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Float32), "stepper/speed",
                             &qos) != RCL_RET_OK)
    return false;
  subscriptionReady = true;
  if (rclc_executor_init(&executor, &support.context, 1, &allocator) != RCL_RET_OK)
    return false;
  executorReady = true;
  if (rclc_executor_add_subscription(&executor, &subscriber, &speed_msg, &speed_callback,
                                     ON_NEW_DATA) != RCL_RET_OK)
    return false;
  return true;
}

// Stop if motor-speed commands stop arriving.
constexpr unsigned long COMMAND_TIMEOUT_MS = 300;
unsigned long lastSpeedCommandMs = 0;

// Callback for receiving speed in steps/sec
void speed_callback(const void *msgin) {
  const std_msgs__msg__Float32 *msg = (const std_msgs__msg__Float32 *)msgin;
  float inputSpeed = msg->data;

  if (!isfinite(inputSpeed)) {
    currentSpeed = 0.0f;
    stepper.setSpeed(0.0f);
    return;
  }

  lastSpeedCommandMs = millis();
  agentPingFailures = 0;

  currentSpeed = inputSpeed;
  stepper.setSpeed(currentSpeed);
}

void setup() {
  stepper.setMaxSpeed(2000.0f * microStep);
  stopMotor();
  set_microros_transports();
  delay(2000);
}

void loop() {
  const unsigned long now = millis();
  if (!rosReady) {
    stopMotor();
    if ((unsigned long)(now - lastAgentCheckMs) >= AGENT_CHECK_INTERVAL_MS) {
      lastAgentCheckMs = now;
      if (rmw_uros_ping_agent(AGENT_PING_TIMEOUT_MS, 1) == RMW_RET_OK) {
        rosReady = createEntities();
        if (!rosReady)
          destroyEntities();
        agentPingFailures = 0;
        lastSpeedCommandMs = millis();
      }
    }
    return;
  }
  const rcl_ret_t result = rclc_executor_spin_some(&executor, RCL_US_TO_NS(10));
  if (result != RCL_RET_OK && result != RCL_RET_TIMEOUT) {
    destroyEntities();
    return;
  }
  if ((unsigned long)(millis() - lastSpeedCommandMs) > COMMAND_TIMEOUT_MS)
    stopMotor();
  // Agent probes may block: perform them only while stopped so they cannot
  // interrupt software-generated STEP pulses. Missing commands already stop us.
  if (currentSpeed == 0.0f && (unsigned long)(now - lastAgentCheckMs) >= AGENT_CHECK_INTERVAL_MS) {
    lastAgentCheckMs = now;
    if (rmw_uros_ping_agent(AGENT_PING_TIMEOUT_MS, 1) == RMW_RET_OK) {
      agentPingFailures = 0;
    } else if (++agentPingFailures >= MAX_AGENT_PING_FAILURES) {
      destroyEntities();
      return;
    }
  }
  stepper.runSpeed();
}
