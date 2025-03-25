# Digital Twin Pointcloud optimizer

## How to use

(*) if not on MACOS, modify the script ./install.sh to have only 
`pip install "git+https://github.com/facebookresearch/pytorch3d.git"`
or checkout the official pytorch3d installation page.

Use virtualenv (not venv):

```sh
brew install pipx   # on MacOS
pipx install virtualenv
virtualenv venv
source venv/bin/activate
# ./install.sh -- no longer necesarry as removed   pytorch3d as a dependency
pip install -r requirements.txt
```

```sh
python3 main.py
# or 
make





# and then
make visualize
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