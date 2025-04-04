# Digital Twin Pointcloud optimizer

## How to use

```sh
brew install pipx   # on MacOS
pipx install virtualenv
virtualenv venv
source venv/bin/activate
# ./install.sh -- no longer necesarry as removed   pytorch3d as a dependency
pip install -r requirements.txt
```

```sh
python3.11 main.py
# or 
make
# or
python3.11 bayesian_test.py




# and then
make visualize
```

To package application, run
```sh
./package.sh
```

and then copy paperYong.zip into https://colab.research.google.com/drive/1NCsgLwqATucfGTXeq-zE_tdnc7lwOdR0?usp=sharing

or use the local GPU


... or use Makefile

```sh
make help
```