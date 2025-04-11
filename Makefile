build:
	python3.11 main.py
	echo
	echo "Done"
	echo "Check log.txt"

install-dev:
	pip install -r requirements.txt
	echo
	echo "Installed all deps!"

visualize:
	python3.11 visualize.py
	echo
	echo "Saved in combined_transformed_mesh.obj"

render:
	python3.11 renderer_test.py

clean:
	rm -rf paperYong.zip core logs reports small_model package.sh visualize.py .gitignore *.png *.md install.sh main.py visualize.py requirements.txt Makefile combined_transformed_mesh.obj

package:
	./package.sh
	echo 
	echo "Packaged in paperYong.zip!"

help:
	echo "make [build (runs main), install-dev (installs deps), visualize (saves log to combined_transformed_mesh), clean (cleans up), package (packages app - for google notebook)]"

report:
	cp ./logs/log.txt ./logs/.backup__log.txt
	[ "$(check)" != "log" ] && cp ./logs/$(check).txt ./logs/log.txt || true
	python3.11 visualize.py
	@bash -c 'NAME=./reports/$(check)_$$(date +%s%3N); mkdir -p $$NAME; mv ./logs/log.txt $$NAME/; mv ./combined_transformed_mesh.obj $$NAME'
	cp ./logs/.backup__log.txt ./logs/log.txt

