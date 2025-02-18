# Digital Twin Pointcloud optimizer

## How to use

Use virtualenv (not venv):

```sh
brew install pipx   # on MacOS
pipx install virtualenv
virtualenv venv
source venv/bin/activate
./install.sh
pip install -r requirements.txt
```

```sh
python3 main.py
```

To package application, run
```sh
./package.sh
```

and then copy paperYong.zip into https://colab.research.google.com/drive/1NCsgLwqATucfGTXeq-zE_tdnc7lwOdR0?usp=sharing


... or use Makefile

```sh
make help
```