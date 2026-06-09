//controller_cpp.cpp
// UR5e Webots controller with OpenCV QR detection, URL fetching, and state machine

#include <webots/Robot.hpp>
#include <webots/Camera.hpp>
#include <webots/Motor.hpp>
#include <webots/DistanceSensor.hpp>
#include <webots/PositionSensor.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/imgproc.hpp>
#include <curl/curl.h>
#include <iostream>
#include <string>
#include <regex>
#include <vector>
#include <cstring>

#define TIME_STEP 32

// Arm joint names (adjust to your UR5e model)
const std::vector<std::string> JOINT_NAMES = {
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint"
};

// Finger joint names for gripper
const std::vector<std::string> FINGER_NAMES = {
    "finger_1_joint_1",
    "finger_2_joint_1",
    "finger_middle_joint_1"
};

// Target positions for the three carts (joint angles, same order as JOINT_NAMES)
const std::vector<double> TARGET_A = {-2.0,  2.2,  -2.38, -1.51};  // BOX_A → red
const std::vector<double> TARGET_B = {-1.88, -2.14, -2.38, -1.51}; // BOX_B → blue
const std::vector<double> TARGET_C = {-2.5,  -1.3,  -2.4,  -1.50}; // BOX_C → yellow
const std::vector<double> HOME_POS = {0.0, 0.0, 0.0, 0.0};

// State machine
enum State {
    WAITING,
    GRASPING,
    ROTATING,
    RELEASING,
    ROTATING_BACK
};

// ----------------------------------------------------------------------
// HTTP fetch helper (libcurl)
// ----------------------------------------------------------------------
struct MemoryStruct {
    char *memory;
    size_t size;
};

static size_t WriteMemoryCallback(void *contents, size_t size, size_t nmemb, void *userp) {
    size_t realsize = size * nmemb;
    struct MemoryStruct *mem = (struct MemoryStruct *)userp;
    char *ptr = (char*)realloc(mem->memory, mem->size + realsize + 1);
    if (!ptr) return 0;
    mem->memory = ptr;
    memcpy(&(mem->memory[mem->size]), contents, realsize);
    mem->size += realsize;
    mem->memory[mem->size] = 0;
    return realsize;
}

std::string fetchUrl(const std::string &url) {
    CURL *curl;
    CURLcode res;
    struct MemoryStruct chunk;
    chunk.memory = (char*)malloc(1);
    chunk.size = 0;

    curl = curl_easy_init();
    if (!curl) return "";

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteMemoryCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, (void*)&chunk);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36");
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 3L);

    res = curl_easy_perform(curl);
    if (res != CURLE_OK) {
        std::cerr << "  [url] fetch failed: " << curl_easy_strerror(res) << std::endl;
        free(chunk.memory);
        curl_easy_cleanup(curl);
        return "";
    }

    std::string result(chunk.memory, chunk.size);
    free(chunk.memory);
    curl_easy_cleanup(curl);
    return result;
}

// ----------------------------------------------------------------------
// Box label extraction from raw text
// ----------------------------------------------------------------------
std::string extractBoxLabel(const std::string &text) {
    std::regex pattern(R"(BOX_([A-Za-z0-9]+))", std::regex::icase);
    std::smatch match;
    if (std::regex_search(text, match, pattern)) {
        std::string label = match[1].str();
        std::transform(label.begin(), label.end(), label.begin(), ::toupper);
        return label; // "A", "B", or "C"
    }
    return "";
}

// ----------------------------------------------------------------------
// Main controller
// ----------------------------------------------------------------------
int main(int argc, char **argv) {
    using namespace webots;

    Robot *robot = new Robot();

    // ---------- Camera ----------
    Camera *camera = robot->getCamera("camera");
    if (!camera) {
        std::cerr << "Camera not found!" << std::endl;
        return 1;
    }
    camera->enable(TIME_STEP);
    int camW = camera->getWidth();
    int camH = camera->getHeight();
    std::cout << "[init] Camera " << camW << "x" << camH << std::endl;

    // ---------- Arm motors ----------
    std::vector<Motor*> armMotors;
    for (const auto &name : JOINT_NAMES) {
        Motor *m = robot->getMotor(name);
        if (m) {
            m->setVelocity(1.5);
            armMotors.push_back(m);
        } else {
            std::cerr << "Motor " << name << " not found!" << std::endl;
        }
    }

    // ---------- Gripper motors ----------
    std::vector<Motor*> gripperMotors;
    for (const auto &name : FINGER_NAMES) {
        Motor *m = robot->getMotor(name);
        if (m) {
            gripperMotors.push_back(m);
        }
    }

    // ---------- Sensors ----------
    DistanceSensor *distSensor = robot->getDistanceSensor("distance sensor");
    if (distSensor) distSensor->enable(TIME_STEP);

    PositionSensor *wristSensor = robot->getPositionSensor("wrist_1_joint_sensor");
    if (wristSensor) wristSensor->enable(TIME_STEP);

    // ---------- OpenCV QR detector ----------
    cv::QRCodeDetector qrDecoder;

    // ---------- State variables ----------
    State state = WAITING;
    int counter = 0;
    std::string detectedBox = "";   // "A", "B", or "C"
    int frameSkip = 0;
    const int SCAN_EVERY_N_FRAMES = 5;   // reduce CPU load

    // ---------- Main loop ----------
    while (robot->step(TIME_STEP) != -1) {
        // 1. Read sensors
        double dist = distSensor ? distSensor->getValue() : 9999.0;
        double wristPos = wristSensor ? wristSensor->getValue() : 0.0;

        // 2. QR detection (skip frames to save CPU)
        std::string currentLabel = "";
        if (frameSkip <= 0) {
            const unsigned char *imgData = camera->getImage();
            if (imgData) {
                // Webots image is BGRA, convert to BGR for OpenCV
                cv::Mat bgra(camH, camW, CV_8UC4, const_cast<unsigned char*>(imgData));
                cv::Mat bgr;
                cv::cvtColor(bgra, bgr, cv::COLOR_BGRA2BGR);

                std::string payload;
                cv::Mat points;
                bool ok = qrDecoder.detectAndDecode(bgr, payload, points);
                if (ok && !payload.empty()) {
                    std::cout << "  [QR] payload: " << payload << std::endl;
                    // First try to extract directly
                    currentLabel = extractBoxLabel(payload);
                    if (currentLabel.empty() && (payload.rfind("http",0) == 0)) {
                        std::cout << "  [QR] fetching URL …" << std::endl;
                        std::string content = fetchUrl(payload);
                        if (!content.empty())
                            currentLabel = extractBoxLabel(content);
                    }
                    if (!currentLabel.empty())
                        std::cout << "  [QR] label → " << currentLabel << std::endl;
                }
            }
            frameSkip = SCAN_EVERY_N_FRAMES;
        } else {
            frameSkip--;
        }

        // 3. State machine
        if (counter <= 0) {
            switch (state) {
                case WAITING:
                    if (dist < 200.0 && !currentLabel.empty()) {
                        detectedBox = currentLabel;
                        state = GRASPING;
                        counter = 8;
                        std::cout << "Object in range | BOX_" << detectedBox << " | Grasping …" << std::endl;
                        // Close gripper
                        for (auto *m : gripperMotors)
                            m->setPosition(0.85);
                    }
                    break;

                case GRASPING:
                    {
                        std::cout << "Moving to cart ";
                        const std::vector<double> *target = &HOME_POS;
                        if (detectedBox == "A") {
                            std::cout << "A (red)" << std::endl;
                            target = &TARGET_A;
                        } else if (detectedBox == "C") {
                            std::cout << "C (yellow)" << std::endl;
                            target = &TARGET_C;
                        } else {
                            std::cout << "B (blue)" << std::endl;
                            target = &TARGET_B;
                        }
                        for (size_t i = 0; i < armMotors.size() && i < target->size(); ++i)
                            armMotors[i]->setPosition((*target)[i]);
                        state = ROTATING;
                    }
                    break;

                case ROTATING:
                    if (wristPos < -2.3) {
                        counter = 8;
                        state = RELEASING;
                        std::cout << "Releasing …" << std::endl;
                        for (auto *m : gripperMotors)
                            m->setPosition(m->getMinPosition());  // open
                    }
                    break;

                case RELEASING:
                    // Home arm
                    for (size_t i = 0; i < armMotors.size(); ++i)
                        armMotors[i]->setPosition(HOME_POS[i]);
                    state = ROTATING_BACK;
                    std::cout << "Returning to home …" << std::endl;
                    break;

                case ROTATING_BACK:
                    if (wristPos > -0.1) {
                        detectedBox = "";
                        state = WAITING;
                        std::cout << "Ready – waiting for next object …" << std::endl;
                    }
                    break;
            }
        }
        counter--;
    }

    delete robot;
    return 0;
}