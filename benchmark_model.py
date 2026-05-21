from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier


def find_optimal_params(
		model_name,
		model,
		X_normalized,
		Y,
		param_grid,
		n_splits=10,
		scoring="f1_weighted",
	):
	print(f"Finding optimal params for {model_name}")
	cross_validation_object = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
	

	grid_search = GridSearchCV(model(), param_grid, cv=cross_validation_object, scoring=scoring)
	grid_search.fit(X_normalized, Y)


	print("Best Params")
	print(grid_search.best_params_)
	print(f"{scoring} : {grid_search.best_score_}")

	print("-"*100)
	return grid_search.best_score_, grid_search.best_params_




def find_optimal_model(
		X_normalized,
		Y,
		n_splits=10,
		scoring="f1_weighted",
	):
	
	# Chaque entree associe un nom de modele a un couple
	# (classe du modele, grille d'hyperparametres a explorer).
	# Le Random Forest est un ensemble d'arbres de decision : il construit
	# beaucoup d'arbres sur des echantillons bootstrap differents et fait
	# voter leurs predictions (bagging). Ses hyperparametres principaux :
	#   - n_estimators : le nombre d'arbres dans la foret
	#   - max_depth    : la profondeur maximale de chaque arbre
	#   - max_features : le nombre de variables tirees au hasard a chaque coupe
	dict_parms_per_model = {
		"KNeighborsClassifier": (KNeighborsClassifier, {'n_neighbors': list(range(1, 100, 2))}),
		"RandomForestClassifier": (RandomForestClassifier, {
			'n_estimators': [100, 200, 300],
			'max_depth': [5, 10, 20, None],
			'max_features': ['sqrt', 'log2'],
		}),
	}

	best_score = -float("inf")
	best_model_name = None
	best_params = None
	for model_name, model_to_optimize in dict_parms_per_model.items():
		score, params = find_optimal_params(
			model_name=model_name,
			model= model_to_optimize[0],
			X_normalized=X_normalized,
			Y=Y,
			param_grid=model_to_optimize[1],
			n_splits=10,
			scoring="f1_weighted",
		)
		if score > best_score:
			best_score = score
			best_model_name = model_name
			best_params = params

	print(f"Le model le plus optimisé est {best_model_name}")
	print(f"Best Params : {best_params}")
	print(f"{scoring} : {best_score}")

	return best_model_name, best_params, best_score