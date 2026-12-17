# Compila el visor OpenGL: make  (requiere freeglut: sudo apt install freeglut3-dev)
CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra

visor: visor.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< -lglut -lGLU -lGL

clean:
	rm -f visor

.PHONY: clean
