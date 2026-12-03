CC = gcc
CFLAGS = -Wall -Wextra -O2

all: exploit triage

triage: triage.c
	$(CC) $(CFLAGS) -o triage triage.c

exploit: exploit.c
	$(CC) $(CFLAGS) -o exploit exploit.c

clean:
	rm -f exploit triage

.PHONY: all clean
