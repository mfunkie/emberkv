class CellError:
    """An error value such as #DIV/0!. Two errors with the same code are equal."""

    def __init__(self, code):
        self.code = code

    def __eq__(self, other):
        return isinstance(other, CellError) and other.code == self.code

    def __hash__(self):
        return hash(self.code)

    def __repr__(self):
        return self.code


class Sheet:
    def set(self, cell, text):
        raise NotImplementedError

    def get(self, cell):
        raise NotImplementedError
