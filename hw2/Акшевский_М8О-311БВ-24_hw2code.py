import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    order = np.argsort(feature_vector)
    feature = np.asarray(feature_vector)[order]
    target = np.asarray(target_vector)[order]

    positions = np.flatnonzero(feature[:-1] != feature[1:]) + 1
    if len(positions) == 0:
        return np.array([]), np.array([]), None, None

    thresholds = feature[positions - 1] / 2 + feature[positions] / 2
    left_positive = np.cumsum(target == 1)[positions - 1]
    right_positive = np.sum(target == 1) - left_positive
    left_size = positions
    right_size = len(target) - positions

    ginis = -2 * (
        left_positive * (left_size - left_positive) / left_size
        + right_positive * (right_size - right_positive) / right_size
    ) / len(target)

    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if (np.all(sub_y == sub_y[0])
                or (self._max_depth is not None and depth >= self._max_depth)
                or (self._min_samples_split is not None and len(sub_y) < self._min_samples_split)):
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split_best = None, None, None, None

        for feature in range(sub_X.shape[1]):
            feature_vector = sub_X[:, feature]

            if self._feature_types[feature] == "categorical":
                categories = np.unique(feature_vector)
                ratios = [np.mean(sub_y[feature_vector == category] == 1) for category in categories]
                categories = categories[np.argsort(ratios, kind="stable")]
                categories_map = {category: i for i, category in enumerate(categories)}
                feature_vector = np.array([categories_map[value] for value in feature_vector])

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            if self._min_samples_leaf is not None:
                left_sizes = np.searchsorted(np.sort(feature_vector), thresholds)
                valid = (left_sizes >= self._min_samples_leaf) & (len(sub_y) - left_sizes >= self._min_samples_leaf)
                thresholds, ginis = thresholds[valid], ginis[valid]
            if len(thresholds) == 0:
                continue

            best = np.argmax(ginis)
            threshold, gini = thresholds[best], ginis[best]
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split_best = feature_vector < threshold
                if self._feature_types[feature] == "categorical":
                    threshold_best = categories[:int(np.ceil(threshold))]
                else:
                    threshold_best = threshold

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = threshold_best

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split_best], sub_y[~split_best], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            go_left = x[feature] < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]

        child = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, child)

    def fit(self, X, y):
        for value, minimum in ((self._max_depth, 1), (self._min_samples_split, 2), (self._min_samples_leaf, 1)):
            if value is not None and (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < minimum):
                raise ValueError("Invalid tree parameter")
        X = np.asarray(X)
        y = np.asarray(y)
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
