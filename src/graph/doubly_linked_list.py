# doubly_linked_list.py
#
# Description: Creates a doubly linked list for graph traversal.
#
# Author: Jose Solomon (miniautonomous@gmail.com)

class Node:
    def __init__(self, layer):
        """
            Each node will be defined by a layer and its associated weights,
            and will have links to the prior and subsequent layer in the network.
        """
        self.layer = layer
        self.prev = None
        self.next = None


class DoublyLinkedList:
    def __init__(self):
        """
            The forward pass will go from the head node to the
            tail node, while the backward pass will proceed in
            the inverse direction.

            Please note: there are usually other methods that are added
            to a doubly linked list that perform a variety of functions,
            (e.g. insert, add node to the front, etc.), but we just need
            to populate a graph with sequential layers by appending them
            to the end of the graph.
        """
        self.head = None
        self.tail = None

    def push_back(self, layer):
        """
            Add layer to the back of the defined graph

        """
        new_layer = Node(layer)
        new_layer.prev = self.tail
        # List is not empty
        if self.tail is not None:
            self.tail.next = new_layer
            self.tail = new_layer
        # List is empty
        else:
            self.head = new_layer
            self.tail = new_layer
