# Convenience entry points; the stage-1 payload belongs to the dOS smoke tests.
.PHONY: all boot run smp sdl audio demorun clean
all: boot
boot:
	$(MAKE) -C dos/tests/boot
run:
	$(MAKE) -C dos/tests/boot run
smp:
	$(MAKE) -C dos/tests/smp
sdl:
	$(MAKE) -C dos/tests/sdl sdl-smoke
audio:
	$(MAKE) -C dos/tests/audio tone
demorun:
	./tools/run/demorun.sh
clean:
	$(MAKE) -C dos/tests/boot clean
	$(MAKE) -C dos/tests/smp clean
	$(MAKE) -C dos/tests/sdl clean
	$(MAKE) -C dos/tests/audio clean
