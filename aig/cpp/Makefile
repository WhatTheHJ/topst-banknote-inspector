CXX_AARCH64 ?= aarch64-linux-gnu-g++
CXX_HOST    ?= g++
CXXFLAGS    := -O2 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -pthread -Ithird_party/ndnpu
LDFLAGS     := -pthread -ldl

STB_DIR     := third_party/stb
STB_IMG     := $(STB_DIR)/stb_image.h
STB_WRITE   := $(STB_DIR)/stb_image_write.h
SRC         := src/main.cpp
HEADERS     := $(wildcard src/*.hpp)

.PHONY: all aarch64 host fetch-stb clean

all: aarch64

fetch-stb: $(STB_IMG) $(STB_WRITE)

$(STB_IMG):
	@mkdir -p $(STB_DIR)
	curl -fsSL https://raw.githubusercontent.com/nothings/stb/master/stb_image.h -o $(STB_IMG)

$(STB_WRITE):
	@mkdir -p $(STB_DIR)
	curl -fsSL https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h -o $(STB_WRITE)

aarch64: fetch-stb $(SRC) $(HEADERS)
	@mkdir -p build
	$(CXX_AARCH64) $(CXXFLAGS) $(SRC) -o build/aig_server_aarch64 $(LDFLAGS)
	@echo "[OK] Built build/aig_server_aarch64"

host: fetch-stb $(SRC) $(HEADERS)
	@mkdir -p build
	$(CXX_HOST) $(CXXFLAGS) $(SRC) -o build/aig_server_host $(LDFLAGS)
	@echo "[OK] Built build/aig_server_host"

clean:
	rm -rf build
