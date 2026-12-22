"""The first board picker, and what every picker shares:

* ``features``  numbers from a diagram and from a board
* ``space``     the family boards a picker chooses among
* ``inputs``    where the inputs go on a board
* ``npgraph``   the first picker, a graph network that reads the diagram but
                not the spider order (``board_net`` replaces it)
"""
