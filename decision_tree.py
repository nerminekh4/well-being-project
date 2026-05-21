from data_loader import load_normalized_data
import math
from data_loader import load_normalized_data
import itertools
import random
import math


# La classe DecisionTree encapsule toute la logique de l'arbre de decision.
# Comme pour le KNN, une classe regroupe des donnees (attributs) et des
# comportements (methodes) dans un seul objet coherent.
# Difference importante avec le KNN : le KNN est un "lazy learner" (il ne fait
# que memoriser), alors que l'arbre de decision est un "eager learner" : il
# CONSTRUIT reellement un modele lors de l'entrainement (une suite de questions).
class DecisionTree:

	# __init__ est le "constructeur" : il s'execute des qu'on cree un objet.
	# self designe l'objet lui-meme. Les hyperparametres regles ici controlent
	# la forme finale de l'arbre et permettent de lutter contre le sur-apprentissage.
	def __init__(self, max_depth=10, min_samples_split=2, criterion="gini"):
		self.max_depth = max_depth                  # profondeur maximale autorisee
		self.min_samples_split = min_samples_split  # nb minimal d'exemples pour couper un noeud
		self.criterion = criterion                  # mesure d'impurete : "gini" ou "entropy"


	# Phase 1 - Entrainement.
	# On convertit les entrees en listes Python pures (contrainte "full vanilla" :
	# on n'utilise aucune librairie de machine learning), puis on lance la
	# construction recursive de l'arbre a partir de la racine (profondeur 0).
	def fit(self, X, Y):
		self.X_train = [list(current_row) for current_row in X]
		self.Y_train = list(Y)
		self.set_of_labels = set(self.Y_train)

		self.root_node = self.build_tree(self.X_train, self.Y_train, current_depth=0)


	# Construction recursive de l'arbre.
	# Un noeud est represente par un dictionnaire :
	#   - feuille : {"is_leaf": True,  "predicted_label": ...}
	#   - interne : {"is_leaf": False, "feature_index": ..., "threshold": ...,
	#                "left_child": ..., "right_child": ...}
	def build_tree(self, X_subset, Y_subset, current_depth):
		number_of_samples = len(Y_subset)
		set_of_labels_in_node = set(Y_subset)

		# Conditions d'arret : dans ces 3 cas on cree une FEUILLE.
		#   (1) le noeud est pur : tous les exemples ont la meme classe
		#   (2) on a atteint la profondeur maximale autorisee
		#   (3) il ne reste plus assez d'exemples pour couper proprement
		if len(set_of_labels_in_node) == 1 \
				or current_depth >= self.max_depth \
				or number_of_samples < self.min_samples_split:
			return self.create_leaf(Y_subset)

		# Recherche de la meilleure question : quelle feature et quel seuil
		# separent le mieux les classes ?
		best_feature_index, best_threshold, best_gain = self.find_best_split(X_subset, Y_subset)

		# Si aucune coupe n'apporte d'information (gain nul), on cree une feuille.
		if best_feature_index is None or best_gain <= 0:
			return self.create_leaf(Y_subset)

		# On partage les donnees en deux groupes selon la meilleure question.
		X_left, Y_left, X_right, Y_right = self.split_dataset(
			X_subset, Y_subset, best_feature_index, best_threshold
		)

		# Appels recursifs : chaque groupe devient un sous-arbre.
		left_child = self.build_tree(X_left, Y_left, current_depth + 1)
		right_child = self.build_tree(X_right, Y_right, current_depth + 1)

		return {
			"is_leaf": False,
			"feature_index": best_feature_index,
			"threshold": best_threshold,
			"left_child": left_child,
			"right_child": right_child,
		}


	# Cree une feuille : la classe predite est la classe majoritaire du noeud.
	def create_leaf(self, Y_subset):
		predicted_label = DecisionTree.most_common_label(Y_subset)
		return {"is_leaf": True, "predicted_label": predicted_label}


	# Cherche la meilleure coupe en testant chaque feature et chaque seuil candidat.
	# "Meilleure" = celle qui maximise le gain d'information (la reduction
	# d'impurete entre le noeud parent et ses deux enfants).
	def find_best_split(self, X_subset, Y_subset):
		impurity_before_split = self.compute_impurity(Y_subset)
		number_of_features = len(X_subset[0])

		best_feature_index = None
		best_threshold = None
		best_gain = 0.0

		for feature_index in range(number_of_features):
			candidate_thresholds = DecisionTree.get_candidate_thresholds(X_subset, feature_index)

			for threshold in candidate_thresholds:
				X_left, Y_left, X_right, Y_right = self.split_dataset(
					X_subset, Y_subset, feature_index, threshold
				)

				# Une coupe n'est valide que si elle produit deux groupes non vides.
				if len(Y_left) == 0 or len(Y_right) == 0:
					continue

				information_gain = self.compute_information_gain(
					impurity_before_split, Y_left, Y_right
				)

				if information_gain > best_gain:
					best_gain = information_gain
					best_feature_index = feature_index
					best_threshold = threshold

		return best_feature_index, best_threshold, best_gain


	# Renvoie une liste de seuils candidats pour une feature donnee.
	# On trie les valeurs distinctes et on prend les milieux entre deux valeurs
	# consecutives. Pour rester rapide en pur Python, on limite le nombre de
	# seuils testes (sinon, sur 10000 exemples, le calcul serait tres long).
	@staticmethod
	def get_candidate_thresholds(X_subset, feature_index, max_thresholds=20):
		sorted_unique_values = sorted(set(current_row[feature_index] for current_row in X_subset))

		if len(sorted_unique_values) <= 1:
			return []

		midpoints = [
			(sorted_unique_values[position] + sorted_unique_values[position + 1]) / 2
			for position in range(len(sorted_unique_values) - 1)
		]

		if len(midpoints) > max_thresholds:
			step = len(midpoints) // max_thresholds
			midpoints = midpoints[::step]

		return midpoints


	# Separe (X, Y) en deux groupes : feature <= seuil a gauche, feature > seuil a droite.
	@staticmethod
	def split_dataset(X_subset, Y_subset, feature_index, threshold):
		X_left, Y_left = [], []
		X_right, Y_right = [], []

		for current_row, current_label in zip(X_subset, Y_subset):
			if current_row[feature_index] <= threshold:
				X_left.append(current_row)
				Y_left.append(current_label)
			else:
				X_right.append(current_row)
				Y_right.append(current_label)

		return X_left, Y_left, X_right, Y_right


	# Gain d'information = impurete du parent - impurete moyenne des deux enfants.
	# L'impurete des enfants est ponderee par leur taille (un grand groupe compte plus).
	def compute_information_gain(self, impurity_before_split, Y_left, Y_right):
		total_number_of_samples = len(Y_left) + len(Y_right)
		weight_left = len(Y_left) / total_number_of_samples
		weight_right = len(Y_right) / total_number_of_samples

		impurity_after_split = weight_left * self.compute_impurity(Y_left) \
								+ weight_right * self.compute_impurity(Y_right)

		return impurity_before_split - impurity_after_split


	# Aiguille vers le bon calcul d'impurete selon le critere choisi a la creation.
	def compute_impurity(self, Y_subset):
		if self.criterion == "gini":
			return DecisionTree.gini_impurity(Y_subset)
		elif self.criterion == "entropy":
			return DecisionTree.entropy(Y_subset)
		else:
			raise Exception("The criterion must be 'gini' or 'entropy'")


	# Impurete de Gini : probabilite de mal classer un exemple tire au hasard
	# si on lui attribue une classe au hasard selon les proportions du noeud.
	# Formule : Gini = 1 - somme( proportion_de_la_classe ** 2 )
	# 0.0 = noeud parfaitement pur (une seule classe presente).
	@staticmethod
	def gini_impurity(Y_subset):
		number_of_samples = len(Y_subset)
		if number_of_samples == 0:
			return 0.0

		gini_value = 1.0
		for label in set(Y_subset):
			proportion = Y_subset.count(label) / number_of_samples
			gini_value -= proportion ** 2

		return gini_value


	# Entropie : quantite de "desordre" dans le noeud, exprimee en bits.
	# Formule : Entropy = - somme( proportion * log2(proportion) )
	# 0.0 = noeud parfaitement pur.
	@staticmethod
	def entropy(Y_subset):
		number_of_samples = len(Y_subset)
		if number_of_samples == 0:
			return 0.0

		entropy_value = 0.0
		for label in set(Y_subset):
			proportion = Y_subset.count(label) / number_of_samples
			if proportion > 0:
				entropy_value -= proportion * math.log2(proportion)

		return entropy_value


	# Renvoie la classe la plus frequente d'une liste d'etiquettes.
	@staticmethod
	def most_common_label(Y_subset):
		label_occurences = {}
		for current_label in Y_subset:
			label_occurences[current_label] = label_occurences.get(current_label, 0) + 1

		return max(label_occurences, key=label_occurences.get)


	# Phase 2 - Prediction.
	# On part de la racine et on descend dans l'arbre : a chaque noeud interne,
	# on repond a la question (feature <= seuil ?) et on va a gauche ou a droite.
	# On s'arrete sur une feuille, qui contient la classe predite.
	def predict(self, x_to_forecast):
		if not hasattr(self, "root_node"):
			raise Exception("The model is not fit")

		x_to_forecast = list(x_to_forecast)
		current_node = self.root_node

		while not current_node["is_leaf"]:
			feature_index = current_node["feature_index"]
			threshold = current_node["threshold"]

			if x_to_forecast[feature_index] <= threshold:
				current_node = current_node["left_child"]
			else:
				current_node = current_node["right_child"]

		return current_node["predicted_label"]

# Evaluation du modele : proportion de predictions correctes (accuracy)
	# sur un jeu de test que le modele n'a pas vu pendant l'entrainement.
	def evaluate(self, X_test, Y_test):
		X_test_as_list = [list(current_row) for current_row in X_test]
		Y_test_as_list = list(Y_test)

		number_of_correct_predictions = 0
		for current_row, true_label in zip(X_test_as_list, Y_test_as_list):
			predicted_label = self.predict(current_row)
			if predicted_label == true_label:
				number_of_correct_predictions += 1

		accuracy = number_of_correct_predictions / len(Y_test_as_list)
		return accuracy

# Grid search artisanal : teste toutes les combinaisons d'hyperparametres
	# fournies dans param_grid et garde celle qui obtient la meilleure accuracy
	# moyenne en validation croisee.
	def grid_search(self, X, Y, param_grid, n_splits=5):
		parameter_names = list(param_grid.keys())
		list_of_value_lists = [param_grid[parameter_name] for parameter_name in parameter_names]

		best_score = -float("inf")
		best_params = None

		# itertools.product genere le produit cartesien : toutes les combinaisons.
		for combination in itertools.product(*list_of_value_lists):
			current_params = dict(zip(parameter_names, combination))
			current_score = DecisionTree.cross_validate(X, Y, current_params, n_splits)

			print(f"Params : {current_params} -> accuracy : {current_score}")

			if current_score > best_score:
				best_score = current_score
				best_params = current_params

		print("-" * 100)
		print(f"Best Params : {best_params}")
		print(f"accuracy : {best_score}")
		return best_params, best_score


	# Validation croisee a k plis (k-fold cross validation) :
	# on coupe les donnees en n_splits morceaux ; a chaque tour, un morceau sert
	# de test et les autres servent a l'entrainement. On fait la moyenne des
	# accuracy obtenues. Cela donne une estimation plus fiable qu'un seul test.
	@staticmethod
	def cross_validate(X, Y, params, n_splits):
		X_as_list = [list(current_row) for current_row in X]
		Y_as_list = list(Y)

		shuffled_indexes = list(range(len(Y_as_list)))
		random.seed(42)
		random.shuffle(shuffled_indexes)

		fold_size = len(shuffled_indexes) // n_splits
		list_of_scores = []

		for fold_number in range(n_splits):
			start_position = fold_number * fold_size
			end_position = start_position + fold_size

			test_indexes = shuffled_indexes[start_position:end_position]
			train_indexes = shuffled_indexes[:start_position] + shuffled_indexes[end_position:]

			X_train = [X_as_list[selected_index] for selected_index in train_indexes]
			Y_train = [Y_as_list[selected_index] for selected_index in train_indexes]
			X_test = [X_as_list[selected_index] for selected_index in test_indexes]
			Y_test = [Y_as_list[selected_index] for selected_index in test_indexes]

			candidate_model = DecisionTree(**params)
			candidate_model.fit(X_train, Y_train)
			list_of_scores.append(candidate_model.evaluate(X_test, Y_test))

		return sum(list_of_scores) / len(list_of_scores)

if __name__ == "__main__":
	X_normalized, Y, standard_scaler_object = load_normalized_data(file_path="bienetre.csv")

	decision_tree_object = DecisionTree(max_depth=10, min_samples_split=2, criterion="gini")
	decision_tree_object.fit(X_normalized, Y)

	print(decision_tree_object.predict(X_normalized[7]))
	print(Y[7])