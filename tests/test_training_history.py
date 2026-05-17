"""
正式回归测试：训练历史记录机制
测试集：mlfromscratch.tests.test_training_history

覆盖模型：
  - LinearRegression
  - LogisticRegression
  - Perceptron
  - MultilayerPerceptron
  - NeuralNetwork

验证点：
  1. epoch 数量正确性（历史记录长度等于训练轮数）
  2. 指标 key 正确性（不同模型记录的字段符合预期）
  3. 字典/属性一致访问方式（history['loss'] == history.loss）
  4. 重复 fit 完全清空旧 history（不残留任何第一次的指标）
  5. HistoryMixin 公共 API 稳定性（_reset_history / _record_epoch）
  6. Examples 展示收口（只能通过 print_training_history_summary 读取 history）
"""
from __future__ import print_function, division
import os
import re
import numpy as np
from sklearn import datasets
from sklearn.datasets import make_regression

from mlfromscratch.utils import train_test_split, normalize, to_categorical, accuracy_score
from mlfromscratch.supervised_learning import (
    LinearRegression, LogisticRegression, Perceptron
)
from mlfromscratch.supervised_learning.multilayer_perceptron import MultilayerPerceptron
from mlfromscratch.deep_learning import NeuralNetwork
from mlfromscratch.deep_learning.optimizers import Adam
from mlfromscratch.deep_learning.loss_functions import CrossEntropy, SquareLoss
from mlfromscratch.deep_learning.layers import Dense, Activation
from mlfromscratch.utils import HistoryMixin


# ============================================================================
# 断言工具
# ============================================================================
def assert_equal(actual, expected, msg=""):
    assert actual == expected, "%s: expected %s, got %s" % (msg, expected, actual)


def assert_in(item, container, msg=""):
    assert item in container, "%s: '%s' not in %s" % (msg, item, container)


def assert_true(condition, msg=""):
    assert condition, msg


def assert_histories_disjoint(first_loss, second_loss, msg=""):
    """断言两次训练的历史是完全独立的——长度不同或首个值不同（因随机初始化）。"""
    assert_true(
        len(first_loss) != len(second_loss) or not np.isclose(first_loss[0], second_loss[0]),
        msg
    )


# ============================================================================
# 测试用例
# ============================================================================
def test_linear_regression():
    print("\n=== Testing LinearRegression ===")
    X, y = make_regression(n_samples=100, n_features=1, noise=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, seed=42)

    # ---- 第一次 fit：100 epoch ----
    n_epochs_1 = 100
    model = LinearRegression(n_iterations=n_epochs_1)
    model.fit(X_train, y_train)

    assert_equal(model.history.epochs, n_epochs_1, "first epochs count")
    assert_equal(len(model.history), n_epochs_1, "first len(history)")
    assert_equal(set(model.history.keys()), {'loss', 'learning_rate'}, "first history keys")

    # 验证一致访问方式
    loss_1_dict = model.history['loss']
    loss_1_attr = model.history.loss
    assert_equal(len(loss_1_dict), n_epochs_1, "dict access length")
    assert_equal(len(loss_1_attr), n_epochs_1, "attr access length")
    assert_true(np.allclose(loss_1_dict, loss_1_attr), "dict/attr access consistency")
    assert_true(loss_1_dict[0] > loss_1_dict[-1], "loss should decrease")

    first_loss = list(model.history['loss'])
    first_learning_rate = list(model.history['learning_rate'])

    # ---- 第二次 fit：50 epoch（更少）----
    n_epochs_2 = 50
    model.n_iterations = n_epochs_2
    model.fit(X_train, y_train)

    # 核心断言：第二次训练后 history 长度只等于第二次 epoch
    assert_equal(model.history.epochs, n_epochs_2, "second epochs count")
    assert_equal(len(model.history), n_epochs_2, "second len(history)")

    # 核心断言：不残留第一次的任何指标值
    second_loss = model.history['loss']
    assert_equal(len(second_loss), n_epochs_2, "second loss length")
    assert_true(len(second_loss) < len(first_loss),
                "second history should be shorter, not appended")
    assert_histories_disjoint(first_loss, second_loss,
                              "history should be fully reset, not retaining old values")

    # learning_rate 同样被重置
    assert_equal(len(model.history['learning_rate']), n_epochs_2,
                 "second learning_rate length")

    print("✓ LinearRegression passed")


def test_logistic_regression():
    print("\n=== Testing LogisticRegression ===")
    data = datasets.load_iris()
    X = normalize(data.data[data.target != 0])
    y = data.target[data.target != 0]
    y[y == 1] = 0
    y[y == 2] = 1
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, seed=1)

    # ---- 第一次 fit：200 epoch ----
    n_epochs_1 = 200
    clf = LogisticRegression(gradient_descent=True)
    clf.fit(X_train, y_train, n_iterations=n_epochs_1)

    assert_equal(clf.history.epochs, n_epochs_1, "first epochs count")
    assert_equal(set(clf.history.keys()), {'loss', 'accuracy', 'learning_rate'},
                 "first history keys")

    acc_1_dict = clf.history['accuracy']
    acc_1_attr = clf.history.accuracy
    assert_true(np.allclose(acc_1_dict, acc_1_attr), "dict/attr access consistency")

    first_loss = list(clf.history['loss'])
    first_acc = list(clf.history['accuracy'])

    # ---- 第二次 fit：100 epoch ----
    n_epochs_2 = 100
    clf.fit(X_train, y_train, n_iterations=n_epochs_2)

    assert_equal(clf.history.epochs, n_epochs_2, "second epochs count")
    assert_equal(len(clf.history['loss']), n_epochs_2, "second loss length")
    assert_equal(len(clf.history['accuracy']), n_epochs_2, "second accuracy length")
    assert_equal(len(clf.history['learning_rate']), n_epochs_2,
                 "second learning_rate length")
    assert_histories_disjoint(first_loss, clf.history['loss'],
                              "history should be fully reset")

    print("✓ LogisticRegression passed")


def test_perceptron():
    print("\n=== Testing Perceptron ===")
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 25)
    y = np.array([[0], [1], [1], [0]] * 25)

    # ---- 第一次 fit：200 epoch ----
    n_epochs_1 = 200
    clf = Perceptron(n_iterations=n_epochs_1, learning_rate=0.1)
    clf.fit(X, y)

    assert_equal(clf.history.epochs, n_epochs_1, "first epochs count")
    assert_equal(set(clf.history.keys()), {'loss', 'accuracy', 'learning_rate'},
                 "first history keys")

    first_loss = list(clf.history['loss'])

    # ---- 第二次 fit：50 epoch ----
    n_epochs_2 = 50
    clf.n_iterations = n_epochs_2
    clf.fit(X, y)

    assert_equal(clf.history.epochs, n_epochs_2, "second epochs count")
    assert_equal(len(clf.history['loss']), n_epochs_2, "second loss length")
    assert_equal(len(clf.history['accuracy']), n_epochs_2, "second accuracy length")
    assert_histories_disjoint(first_loss, clf.history['loss'],
                              "history should be fully reset")

    print("✓ Perceptron passed")


def test_multilayer_perceptron():
    print("\n=== Testing MultilayerPerceptron ===")
    data = datasets.load_digits()
    X = normalize(data.data[:200])
    y = data.target[:200]
    y = to_categorical(y.astype("int"))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, seed=42)

    # ---- 第一次 fit：80 epoch ----
    n_epochs_1 = 80
    clf = MultilayerPerceptron(n_hidden=16, n_iterations=n_epochs_1, learning_rate=0.01)
    clf.fit(X_train, y_train)

    assert_equal(clf.history.epochs, n_epochs_1, "first epochs count")
    assert_equal(set(clf.history.keys()), {'loss', 'accuracy', 'learning_rate'},
                 "first history keys")
    assert_true(clf.history['loss'][0] > clf.history['loss'][-1],
                "loss should decrease")

    first_loss = list(clf.history['loss'])

    # ---- 第二次 fit：30 epoch ----
    n_epochs_2 = 30
    clf.n_iterations = n_epochs_2
    clf.fit(X_train, y_train)

    assert_equal(clf.history.epochs, n_epochs_2, "second epochs count")
    assert_equal(len(clf.history['loss']), n_epochs_2, "second loss length")
    assert_equal(len(clf.history['accuracy']), n_epochs_2, "second accuracy length")
    assert_equal(len(clf.history['learning_rate']), n_epochs_2,
                 "second learning_rate length")
    assert_histories_disjoint(first_loss, clf.history['loss'],
                              "history should be fully reset")

    print("✓ MultilayerPerceptron passed")


def test_neural_network():
    print("\n=== Testing NeuralNetwork ===")
    data = datasets.load_digits()
    X = normalize(data.data[:200])
    y = data.target[:200]
    y = to_categorical(y.astype("int"))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, seed=42)

    def build_model():
        optimizer = Adam(learning_rate=0.001)
        clf = NeuralNetwork(optimizer=optimizer, loss=CrossEntropy,
                            validation_data=(X_test, y_test))
        clf.add(Dense(32, input_shape=(X.shape[1],)))
        clf.add(Activation('relu'))
        clf.add(Dense(10))
        clf.add(Activation('softmax'))
        return clf

    clf = build_model()

    # ---- 第一次 fit：15 epoch ----
    n_epochs_1 = 15
    clf.fit(X_train, y_train, n_epochs=n_epochs_1, batch_size=16)

    assert_equal(clf.history.epochs, n_epochs_1, "first epochs count")
    expected_keys = {'loss', 'accuracy', 'learning_rate', 'val_loss', 'val_accuracy'}
    assert_equal(set(clf.history.keys()), expected_keys, "first history keys")

    # 验证所有字段一致访问
    for key in expected_keys:
        dict_vals = clf.history[key]
        attr_vals = getattr(clf.history, key)
        assert_equal(len(dict_vals), n_epochs_1, "%s dict length" % key)
        assert_equal(len(attr_vals), n_epochs_1, "%s attr length" % key)
        assert_true(np.allclose(dict_vals, attr_vals),
                    "%s dict/attr consistency" % key)

    first_loss = list(clf.history['loss'])
    first_val_loss = list(clf.history['val_loss'])

    # ---- 第二次 fit：5 epoch（更少）----
    n_epochs_2 = 5
    clf.fit(X_train, y_train, n_epochs=n_epochs_2, batch_size=16)

    # 核心断言：第二次训练后所有字段都只等于第二次 epoch 数
    assert_equal(clf.history.epochs, n_epochs_2, "second epochs count")
    for key in expected_keys:
        assert_equal(len(clf.history[key]), n_epochs_2,
                     "second %s length should be %d" % (key, n_epochs_2))

    assert_histories_disjoint(first_loss, clf.history['loss'],
                              "loss history should be fully reset")
    assert_histories_disjoint(first_val_loss, clf.history['val_loss'],
                              "val_loss history should be fully reset")

    # 验证 to_dict 和 __contains__
    hist_dict = clf.history.to_dict()
    assert_equal(set(hist_dict.keys()), expected_keys, "to_dict keys")
    assert_true('loss' in clf.history, "__contains__ positive")
    assert_true('nonexistent' not in clf.history, "__contains__ negative")

    print("✓ NeuralNetwork passed")


def test_history_mixin_stable_api():
    """直接验证 HistoryMixin 公共 API 的稳定性。"""
    print("\n=== Testing HistoryMixin Stable API ===")

    class SimpleModel(HistoryMixin):
        def fit(self, n_epochs):
            self._reset_history()
            for i in range(n_epochs):
                self._record_epoch(
                    loss=10.0 - i,
                    accuracy=0.5 + i * 0.05
                )

    model = SimpleModel()

    # 第一次 fit
    model.fit(10)
    assert_equal(model.history.epochs, 10, "first epochs")
    assert_equal(set(model.history.keys()), {'loss', 'accuracy'}, "first keys")

    first_loss_0 = model.history['loss'][0]

    # 第二次 fit（不同 epoch 数，长度应该完全被重置为 3）
    model.fit(3)
    assert_equal(model.history.epochs, 3, "second epochs")
    assert_equal(len(model.history['loss']), 3, "second loss length")
    assert_equal(len(model.history['accuracy']), 3, "second accuracy length")
    assert_true(len(model.history['loss']) == 3 and len(model.history['accuracy']) == 3,
                "history should be fully reset to new epoch count")

    # 验证不应该有内部方法泄露
    assert_true(hasattr(model, '_reset_history'), "should have _reset_history")
    assert_true(hasattr(model, '_record_epoch'), "should have _record_epoch")
    assert_false = lambda cond, msg: assert_true(not cond, msg)
    assert_false(hasattr(model, '_on_epoch_begin'),
                 "should NOT expose _on_epoch_begin to model")
    assert_false(hasattr(model, '_on_epoch_end'),
                 "should NOT expose _on_epoch_end to model")
    assert_false(hasattr(model, '_log_metrics'),
                 "should NOT expose _log_metrics to model")

    print("✓ HistoryMixin stable API passed")


# ============================================================================
# 源码扫描测试：锁住 examples 不能直接访问 history
# ============================================================================
def test_example_source_code_scan():
    """扫描 examples 源码，禁止直接访问 history 内部字段。

    规则：
    - 禁止出现 `.history['` 或 `.history.` 读取历史数据（调用 plot() 除外）
    - 禁止出现 `_history` 访问内部字段
    - 必须通过 `print_training_history_summary` 读取和展示 history
    """
    print("\n=== Testing Example Source Code Scan ===")

    examples_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'mlfromscratch', 'examples'
    )

    # 监控的示例文件（这些文件之前被修改过，必须遵守约定）
    target_files = [
        'linear_regression.py',
        'logistic_regression.py',
        'multilayer_perceptron.py',
        'gradient_boosting_regressor.py',
    ]

    # 禁止的模式（读取 history 内部数据）
    forbidden_patterns = [
        (re.compile(r"\.history\['"), "直接通过字典访问 history 内部字段"),
        (re.compile(r"\.history\.([a-z])"), "直接通过属性访问 history 内部字段"),
        (re.compile(r"_history"), "访问 _history 内部字段"),
    ]

    # 允许的 history 访问（只用于绘图和统一入口）
    allowed_patterns = [
        'print_training_history_summary',  # 统一入口
        '.history.plot(',                   # 绘图方法
        '.history = None',                  # 初始化赋值
    ]

    for fname in target_files:
        fpath = os.path.join(examples_dir, fname)
        if not os.path.exists(fpath):
            print("  Skipping %s (not found)" % fname)
            continue

        with open(fpath, 'r') as f:
            lines = f.readlines()

        # 必须包含统一入口
        has_unified_entry = any('print_training_history_summary' in line for line in lines)
        assert_true(has_unified_entry,
                    "%s 必须使用 print_training_history_summary 读取 history" % fname)

        # 检查禁止的模式
        for lineno, line in enumerate(lines, 1):
            # 跳过注释行
            stripped = line.strip()
            if stripped.startswith('#'):
                continue

            for pattern, desc in forbidden_patterns:
                match = pattern.search(line)
                if match:
                    matched_text = match.group(0)
                    # 检查是否是允许的模式
                    is_allowed = any(allowed in line for allowed in allowed_patterns)
                    if not is_allowed:
                        raise AssertionError(
                            "%s:%d: 禁止 %s: \"%s\"\n"
                            "所有示例必须通过 print_training_history_summary 读取 history，"
                            "不能直接访问 .history['key'] 或 .history.key"
                            % (fname, lineno, desc, matched_text)
                        )

        print("  ✓ %s 符合规范" % fname)

    print("✓ Example source code scan passed")


# ============================================================================
# 运行器
# ============================================================================
def run_all_tests():
    print("=" * 70)
    print("Running Training History Regression Tests")
    print("=" * 70)

    test_linear_regression()
    test_logistic_regression()
    test_perceptron()
    test_multilayer_perceptron()
    test_neural_network()
    test_history_mixin_stable_api()
    test_example_source_code_scan()

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED ✓")
    print("=" * 70)


if __name__ == "__main__":
    run_all_tests()
