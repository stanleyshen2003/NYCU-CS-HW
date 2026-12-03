CC := riscv64-linux-gnu-gcc
CFLAGS := -static -O2 -Wall
TARGET := sched_demo_314551054
SRC := $(TARGET).c

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f $(TARGET) *.o