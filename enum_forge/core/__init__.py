"""Pure-Python core of Enum Forge (standard library only, no Binary Ninja imports).

Modules:

``model``    IL expression trees, variable references, observations and enum members
``iltree``   bounded, iterative conversion of IL objects into :class:`~.model.ILExpr` trees
``extract``  the constants a variable (and its copies) is switched on, compared with,
             bit-tested against or assigned; candidate variables of a function or a line
``cluster``  observations grouped by bit pattern at the enumeration's width
``classify`` bit flags or sequential values
``layout``   enumeration width and signedness
``naming``   enumeration and member names, prefixes and collision handling
``cenum``    C ``enum`` text: rendering and a bounded parser for edited text
``merge``    adding observed values to an existing enumeration without renaming its members
``forge``    the pipeline: observations -> plan -> proposal -> decision
``review``   reconciling the preview form with the proposal it showed
``errors``   the exceptions raised on purpose
"""
