## base model ##

python evaluate_cli.py --challenge wind --model_type baseline
python evaluate_cli.py --challenge terrain --model_type baseline
python evaluate_cli.py --challenge limp --model_type baseline

## new model ##
python evaluate_cli.py --challenge wind --model_type terrain
python evaluate_cli.py --challenge limp --model_type wind
python evaluate_cli.py --challenge terrain --model_type energy

## hyperparameters ##

python eval_hyperparams.py --type default
python eval_hyperparams.py --type entropy
python eval_hyperparams.py --type low_lr

## DEMO version for test ##

python live_demo.py --challenge energy --energy_pen 2.0
python live_demo.py --challenge limp --limp_reduction 0.8
python live_demo.py --challenge wind --wind_force 300
python live_demo.py --challenge terrain --noise_amp 0.2