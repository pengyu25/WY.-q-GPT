class Value:
    def __init__(self, data: float, prev: tuple = (), op: str = ""):
        self.data = data
        self.grad = 0.0
        self._prev = prev
        self._op = op
        self._backward = lambda: None

    def __add__(self, other: "Value") -> "Value":
        data = self.data + other.data
        prev = (self, other)
        op = "+"
        out = Value(data, prev, op)

        def _backward() -> None:
            self.grad += out.grad * 1.0
            other.grad += out.grad * 1.0

        out._backward = _backward
        return out

    def __mul__(self, other: "Value") -> "Value":
        data = self.data * other.data
        prev = (self, other)
        op = "*"
        out = Value(data, prev, op)

        def _backward() -> None:
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data

        out._backward = _backward
        return out

    def __repr__(self) -> str:
        return f"Value(data={self.data})"

    def backward(self) -> None:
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
