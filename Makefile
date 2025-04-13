all: dirs
	python main.py

dirs:
	mkdir -p output/part1 output/part2 output/part3

clean:
	rm -rf output