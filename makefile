.PHONY: all build debug profile clean run 

CMAKE := cmake

BUILD_DIR := build
BENCHMARK_DIR := benchmark_results

all: clean build run

# 在 Makefile 中，每一行指令都在一个独立的子进程中执行，前面执行的会失效，比如cd
# target下面的命令必须用tab缩进，否则无法识别
# -p: 如果目录已经存在，它会静默成功  @: 终端不会回显命令本身，只会输出命令执行后的结果
build:
	@mkdir -p $(BUILD_DIR)
	@cd $(BUILD_DIR) && $(CMAKE) -DCMAKE_BUILD_TYPE=Release ..
	@$(MAKE) -C $(BUILD_DIR)    

debug:
	@mkdir -p $(BUILD_DIR)
	@cd $(BUILD_DIR) && $(CMAKE) -DCMAKE_BUILD_TYPE=Debug ..
	@$(MAKE) -C $(BUILD_DIR)

profile: 
	@mkdir -p $(BENCHMARK_DIR)
	@sudo /usr/local/cuda/bin/ncu --set full --import-source yes --export $(BENCHMARK_DIR)/kernel_$(KERNEL) --force-overwrite $(BUILD_DIR)/runner $(KERNEL) 1 4096 4096 4096

clean:
	@rm -rf $(BUILD_DIR)

run:
	@$(BUILD_DIR)/runner $(KERNEL) 10 4096 4096 4096
