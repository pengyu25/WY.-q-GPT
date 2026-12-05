import math


class Value:
    """计算图中的一个标量节点，记录数值 data、梯度 grad、产生它的输入节点和运算。"""

    def __init__(self, data: float, prev: tuple = (), op: str = ""):
        self.data = data
        self.grad = 0.0
        self._prev = prev
        self._op = op
        self._backward = lambda: None

    def __add__(self, other: "Value | float") -> "Value":
        if not isinstance(other, Value):
            other = Value(other)
        data = self.data + other.data
        prev = (self, other)
        op = "+"
        out = Value(data, prev, op)

        def _backward() -> None:
            self.grad += out.grad * 1.0
            other.grad += out.grad * 1.0

        out._backward = _backward
        return out

    def __mul__(self, other: "Value | float") -> "Value":
        if not isinstance(other, Value):
            other = Value(other)
        data = self.data * other.data
        prev = (self, other)
        op = "*"
        out = Value(data, prev, op)

        def _backward() -> None:
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data

        out._backward = _backward
        return out

    def __pow__(self, exponent: float) -> "Value":
        assert isinstance(exponent, (int, float))
        data = self.data**exponent
        prev = (self,)
        op = "**"
        out = Value(data, prev, op)

        def _backward() -> None:
            self.grad += out.grad * (exponent * self.data ** (exponent - 1))

        out._backward = _backward
        return out

    def __neg__(self) -> "Value":
        return self * -1

    def __sub__(self, other: "Value | float") -> "Value":
        return self + (-other)

    def __truediv__(self, other: "Value | float") -> "Value":
        return self * other**-1

    def __radd__(self, other: float) -> "Value":
        return self + other

    def __rmul__(self, other: float) -> "Value":
        return self * other

    def __rsub__(self, other: float) -> "Value":
        return Value(other) - self

    def __rtruediv__(self, other: float) -> "Value":
        return Value(other) / self

    def tanh(self) -> "Value":
        data = math.tanh(self.data)
        prev = (self,)
        op = "tanh"
        out = Value(data, prev, op)

        def _backward() -> None:
            self.grad += out.grad * (1 - out.data**2)

        out._backward = _backward
        return out

    def __repr__(self) -> str:
        return f"Value(data={self.data})"

    def backward(self) -> None:
        """从当前节点出发，按拓扑排序的逆序计算图中所有节点相对于当前节点的梯度；梯度是累加的，重复调用前需要先把 grad 清零。"""
        visited: set[Value] = set()
        topo: list[Value] = []

        def build(value: "Value") -> None:
            if value in visited:
                return
            visited.add(value)
            for child in value._prev:
                build(child)
            topo.append(value)

        build(self)
        self.grad = 1.0
        for value in reversed(topo):
            value._backward()
