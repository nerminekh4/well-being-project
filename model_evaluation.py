import itertools
import random


# Classe utilitaire (mixin) qui factorise l'evaluation et l'optimisation des
# modeles de machine learning.
#
# PROBLEME RESOLU - le principe DRY (Don't Repeat Yourself) :
# Les methodes evaluate, cross_validate et grid_search faisaient exactement la
# meme chose dans le KNN et dans l'arbre de decision. Copier-coller ce code
# dans chaque modele est une mauvaise pratique : une correction de bug devrait
# alors etre repetee partout, et on finit toujours par en oublier une.
#
# SOLUTION : on ecrit ce code UNE seule fois ici. Tout modele qui herite de
# BaseModel obtient gratuitement evaluate, cross_validate et grid_search.
# Ces methodes ne connaissent pas l'algorithme : elles s'appuient seulement sur
# self.fit et self.predict, qui sont definis par la classe fille (KNN, DecisionTree).
class BaseModel:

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


	# Validation croisee a k plis (k-fold cross validation) :
	# on coupe les donnees en n_splits morceaux ; a chaque tour, un morceau sert
	# de test et les autres servent a l'entrainement. On fait la moyenne des
	# accuracy obtenues. Cela donne une estimation plus fiable qu'un seul test.
	def cross_validate(self, X, Y, params, n_splits):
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

			# self.__class__ = la classe fille reelle (KNN ou DecisionTree).
			# On reconstruit un modele neuf avec les hyperparametres a tester.
			candidate_model = self.__class__(**params)
			candidate_model.fit(X_train, Y_train)
			list_of_scores.append(candidate_model.evaluate(X_test, Y_test))

		return sum(list_of_scores) / len(list_of_scores)


	# Grid search artisanal : teste toutes les combinaisons d'hyperparametres
	# fournies dans param_grid et garde celle qui obtient la meilleure accuracy
	# moyenne en validation croisee.
	def grid_search(self, X, Y, param_grid, n_splits=5):
		parameter_names = list(param_grid.keys())
		list_of_value_lists = [param_grid[parameter_name] for parameter_name in parameter_names]

		best_score = -float("inf")
		best_params = None

		for combination in itertools.product(*list_of_value_lists):
			current_params = dict(zip(parameter_names, combination))
			current_score = self.cross_validate(X, Y, current_params, n_splits)

			print(f"Params : {current_params} -> accuracy : {current_score}")

			if current_score > best_score:
				best_score = current_score
				best_params = current_params

		print("-" * 100)
		print(f"Best Params : {best_params}")
		print(f"accuracy : {best_score}")
		return best_params, best_score