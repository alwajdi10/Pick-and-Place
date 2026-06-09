# Webots controller Makefile for C++ with OpenCV and libcurl

# --- Settings ---
WEBOTS_HOME ?= /usr/local/webots
CXX = g++
CXXFLAGS = -std=c++11 -O2
INCLUDES = -I$(WEBOTS_HOME)/include/controller/cpp \
           -I/usr/include/opencv4          \
           -I/usr/include
LIBS = -L$(WEBOTS_HOME)/lib/controller \
       -lCppController                   \
       -lopencv_objdetect -lopencv_imgproc -lopencv_core \
       -lcurl

# --- Target ---
TARGET = my_cpp_controller
SOURCES = my_cpp_controller.cpp
OBJECTS = $(SOURCES:.cpp=.o)

# --- Rules ---
all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) -o $@ $^ $(LIBS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

clean:
	rm -f $(OBJECTS) $(TARGET)

# --- For Windows (MinGW) ---
# Replace g++ with x86_64-w64-mingw32-g++ and adjust library paths accordingly.