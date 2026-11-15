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

float currentSpeed = 0.0;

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

  currentSpeed = inputSpeed;
  stepper.setSpeed(currentSpeed);
}

void setup() {
  // Initialise stepper in a stopped state.
  stepper.setMaxSpeed(2000.0f * microStep);
  stepper.setSpeed(0.0f);
  currentSpeed = 0.0f;

  // Configure the default USB serial micro-ROS transport.
  // Do not print debugging messages to this serial interface.
  set_microros_transports();

  // Allow USB and the micro-ROS transport to initialise.
  delay(2000);

  // Wait until the micro-ROS agent becomes available.
  // No motor movement occurs while waiting.
  while (rmw_uros_ping_agent(100, 3) != RMW_RET_OK) {
    currentSpeed = 0.0f;
    stepper.setSpeed(0.0f);
    delay(250);
  }

  allocator = rcl_get_default_allocator();

  // Explicitly use the same ROS domain as the real UR16e.
  constexpr size_t ROS_DOMAIN = 91;

  rcl_init_options_t init_options =
      rcl_get_zero_initialized_init_options();

  if (
      rcl_init_options_init(&init_options, allocator)
          != RCL_RET_OK ||
      rcl_init_options_set_domain_id(&init_options, ROS_DOMAIN)
          != RCL_RET_OK ||
      rclc_support_init_with_options(
          &support,
          0,
          NULL,
          &init_options,
          &allocator
      ) != RCL_RET_OK
  ) {
      // Remain stopped if micro-ROS initialization fails.
      currentSpeed = 0.0f;
      stepper.setSpeed(0.0f);

      while (true) {
          delay(1000);
      }
  }

  // Create the ROS node.
  if (rclc_node_init_default(
      &node,
      "stepper_controller_node",
      "",
      &support
  ) != RCL_RET_OK) {
    while (true) {
      stepper.setSpeed(0.0f);
      delay(1000);
    }
  }

  // Subscribe to the motor speed topic.
  if (rclc_subscription_init_default(
      &subscriber,
      &node,
      ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Float32),
      "stepper/speed"
  ) != RCL_RET_OK) {
    while (true) {
      stepper.setSpeed(0.0f);
      delay(1000);
    }
  }

  // Initialise the executor.
  if (rclc_executor_init(
      &executor,
      &support.context,
      1,
      &allocator
  ) != RCL_RET_OK) {
    while (true) {
      stepper.setSpeed(0.0f);
      delay(1000);
    }
  }

  if (rclc_executor_add_subscription(
      &executor,
      &subscriber,
      &speed_msg,
      &speed_callback,
      ON_NEW_DATA
  ) != RCL_RET_OK) {
    while (true) {
      stepper.setSpeed(0.0f);
      delay(1000);
    }
  }

  // Ready, but motor remains stopped until
  // valid commands arrive from ROS.
  currentSpeed = 0.0f;
  stepper.setSpeed(0.0f);
  lastSpeedCommandMs = millis();
}

void loop() {
  rclc_executor_spin_some(&executor, RCL_US_TO_NS(10));

  if (
    currentSpeed != 0.0f &&
    (unsigned long)(millis() - lastSpeedCommandMs)
      > COMMAND_TIMEOUT_MS
  ) {
    currentSpeed = 0.0f;
    stepper.setSpeed(0.0f);
  }

  stepper.runSpeed();
}
