from __future__ import print_function, division
import numpy as np


class TrainingHistory(object):
    """通用训练历史记录类，用于按 epoch 保存训练过程中的关键指标。

    支持记录的指标包括：损失（loss）、准确率（accuracy）、学习率（learning_rate）、
    早停状态（early_stop）等。可以通过字典方式或属性方式访问历史数据。

    注意：不建议直接使用此类，而是通过 HistoryMixin 的接口来操作。

    Examples:
        >>> history = TrainingHistory()
        >>> history.on_epoch_begin()
        >>> history.log('loss', 0.5)
        >>> history.log('accuracy', 0.85)
        >>> history.on_epoch_end()
        >>> print(history['loss'])
        [0.5]
        >>> print(history.epochs)
        1
    """

    def __init__(self):
        self._history = {}
        self._current_epoch = -1
        self._epoch_data = {}

    def reset(self):
        """清空所有历史记录。"""
        self._history = {}
        self._current_epoch = -1
        self._epoch_data = {}

    def on_epoch_begin(self):
        """在每个 epoch 开始时调用，准备记录当前 epoch 的数据。"""
        self._current_epoch += 1
        self._epoch_data = {}

    def log(self, key, value):
        """记录当前 epoch 的某个指标值。

        Parameters:
        -----------
        key: str
            指标名称，如 'loss', 'accuracy', 'learning_rate', 'val_loss' 等
        value: float
            指标值
        """
        self._epoch_data[key] = value

    def on_epoch_end(self):
        """在每个 epoch 结束时调用，将当前 epoch 的数据保存到历史记录中。"""
        for key, value in self._epoch_data.items():
            if key not in self._history:
                self._history[key] = []
            self._history[key].append(value)
        self._epoch_data = {}

    def record(self, **kwargs):
        """一次记录多个指标。

        Parameters:
        -----------
        **kwargs:
            多个关键字参数，如 record(loss=0.5, accuracy=0.85)
        """
        for key, value in kwargs.items():
            self._epoch_data[key] = value

    @property
    def epochs(self):
        """返回已记录的 epoch 数量。"""
        if not self._history:
            return 0
        return len(next(iter(self._history.values())))

    def keys(self):
        """返回所有已记录的指标名称。"""
        return self._history.keys()

    def values(self):
        """返回所有指标的历史数据。"""
        return self._history.values()

    def items(self):
        """返回所有指标及其历史数据的键值对。"""
        return self._history.items()

    def __getitem__(self, key):
        """通过字典方式获取某个指标的历史数据。"""
        return self._history.get(key, [])

    def __getattr__(self, name):
        """通过属性方式获取某个指标的历史数据。"""
        if name.startswith('_'):
            raise AttributeError(name)
        if name in self._history:
            return self._history[name]
        raise AttributeError("'TrainingHistory' object has no attribute '%s'" % name)

    def __contains__(self, key):
        """检查某个指标是否存在。"""
        return key in self._history

    def __len__(self):
        """返回已记录的 epoch 数量。"""
        return self.epochs

    def __iter__(self):
        """迭代所有已记录的指标名称。"""
        return iter(self._history)

    def to_dict(self):
        """将历史记录转换为字典格式。"""
        return dict(self._history)

    def plot(self, keys=None, figsize=(10, 6)):
        """绘制训练历史曲线。

        Parameters:
        -----------
        keys: list of str, optional
            要绘制的指标名称列表，如 ['loss', 'val_loss']。
            如果为 None，则绘制所有指标。
        figsize: tuple, optional
            图表大小
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib is required for plotting.")
            return

        if keys is None:
            keys = list(self._history.keys())

        if not keys:
            print("No data to plot.")
            return

        n_rows = len(keys)
        fig, axes = plt.subplots(n_rows, 1, figsize=figsize, squeeze=False)

        for i, key in enumerate(keys):
            ax = axes[i, 0]
            if key in self._history:
                ax.plot(self._history[key], label=key)
                ax.set_xlabel('Epoch')
                ax.set_ylabel(key)
                ax.set_title('Training ' + key)
                ax.legend()
                ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def summary(self):
        """打印训练历史摘要。"""
        print("Training History Summary")
        print("=" * 50)
        print("Total epochs: %d" % self.epochs)
        print("-" * 50)
        for key in self._history:
            values = self._history[key]
            if values:
                print("%-20s: min=%.6f, max=%.6f, last=%.6f" % (
                    key, np.min(values), np.max(values), values[-1]))
        print("=" * 50)


class HistoryMixin(object):
    """为模型提供训练历史记录功能的 Mixin 类。

    这是模型记录训练历史的唯一公共入口。模型只需要调用：
    - `_reset_history()`: 在 fit 开始时调用，清空旧历史
    - `_record_epoch(**metrics)`: 在每个 epoch 结束时调用，传入该 epoch 的所有指标

    Examples:
        >>> class MyModel(HistoryMixin):
        ...     def fit(self, X, y, n_epochs=10):
        ...         self._reset_history()
        ...         for epoch in range(n_epochs):
        ...             loss, acc = self._train_one_epoch(X, y)
        ...             self._record_epoch(loss=loss, accuracy=acc)
        ...
        >>> model = MyModel()
        >>> model.fit(X, y)
        >>> print(model.history['loss'])
        >>> model.history.plot()
    """

    def _init_history(self):
        """初始化训练历史记录（内部使用）。"""
        if not hasattr(self, 'history') or self.history is None:
            self.history = TrainingHistory()

    def _reset_history(self):
        """重置训练历史，清空所有旧数据。

        在 fit 开始时必须调用此方法，以确保重复 fit 时不会累积旧数据。
        """
        self._init_history()
        self.history.reset()

    def _record_epoch(self, **metrics):
        """记录一个 epoch 的所有指标。

        Parameters:
        -----------
        **metrics:
            关键字参数，指标名到指标值的映射，例如：
            _record_epoch(loss=0.5, accuracy=0.85, learning_rate=0.01)

        Notes:
        ------
        此方法会自动处理 epoch 的开始和结束，不需要手动调用
        on_epoch_begin 或 on_epoch_end。
        """
        self._init_history()
        self.history.on_epoch_begin()
        for key, value in metrics.items():
            self.history.log(key, value)
        self.history.on_epoch_end()


def print_training_history_summary(model, title="Training History"):
    """统一的训练历史展示入口。所有 examples 必须通过此函数读取和展示 model.history。

    这是 examples 读取训练历史的唯一公共入口。禁止在 example 代码中直接访问
    model.history 的内部字段（如 model.history['loss'] 或 model.history.loss），
    以确保展示逻辑的一致性和可维护性。

    Parameters:
    -----------
    model: object
        训练后的模型对象，必须带有 history 属性（即继承了 HistoryMixin）
    title: str, optional
        展示标题

    Examples:
        >>> from mlfromscratch.utils import print_training_history_summary
        >>> model.fit(X, y)
        >>> print_training_history_summary(model)

    Raises:
    -------
    AttributeError:
        如果 model 没有 history 属性
    """
    if not hasattr(model, 'history') or model.history is None:
        print("No training history available.")
        return

    history = model.history
    if history.epochs == 0:
        print("No training history recorded.")
        return

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print("Total epochs: %d" % history.epochs)
    print("-" * 60)
    for key in sorted(history.keys()):
        values = history[key]
        if values:
            print("%-20s: min=%.6f  max=%.6f  last=%.6f" % (
                key, np.min(values), np.max(values), values[-1]))
    print("=" * 60 + "\n")

