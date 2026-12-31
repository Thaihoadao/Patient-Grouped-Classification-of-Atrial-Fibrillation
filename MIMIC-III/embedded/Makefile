# make headers | make firmware | make host
MODELS = LR RF GB SVM CNN
ARM = -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
FLAGS = -O2 -std=gnu11 -Wall -Wno-unused-const-variable -ffunction-sections -fdata-sections -fno-math-errno -ffp-contract=fast
SRC = af_features.c af_model.c
all: firmware host
headers: ; python3 export_models.py
firmware: $(MODELS:%=build/af_%.elf)
host: $(MODELS:%=build/host_%)
build/af_%.elf: $(SRC) main_stm32.c stm32f405.ld af.h
	@mkdir -p build
	arm-none-eabi-gcc $(ARM) $(FLAGS) -DMODEL_$* $(SRC) main_stm32.c -T stm32f405.ld -nostartfiles --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections -lm -o $@
build/host_%: $(SRC) host_test.c af.h
	@mkdir -p build
	gcc -O2 -std=gnu11 -Wall -Wno-unused-const-variable -DMODEL_$* $(SRC) host_test.c -lm -o $@
clean: ; rm -rf build
