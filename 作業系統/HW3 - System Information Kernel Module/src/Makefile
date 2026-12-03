obj-m += kfetch_mod_314551054.o

# Architecture and cross compiler for RISC-V kernel modules
ARCH ?= riscv
CROSS_COMPILE ?= riscv64-linux-gnu-

# Path to the Linux 6.8 RISC-V devkit
KDIR ?= $(PWD)/linux-v6.8-devkit

# Standard variable pointing to this module directory
PWD := $(shell pwd)


all:
	$(MAKE) -C $(KDIR) \
		ARCH=$(ARCH) \
		CROSS_COMPILE=$(CROSS_COMPILE) \
		M=$(PWD) \
		modules

clean:
	rm -f *.o *.mod *.mod.c *.ko *.symvers *.mod.o *.order .*.cmd
