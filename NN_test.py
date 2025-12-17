import unittest
import NN
from dataset import get_mnist
import wrapper
import numpy

class ClosestTest(unittest.TestCase):
    def test_get_local_mnist(self):
        (a, b, c, d) = get_mnist(online=False)
        self.assertIsNotNone((a, b, c, d))

    def test_get_online_mnist(self):
        (a, b, c, d) = get_mnist(online=True)
        self.assertIsNotNone((a, b, c, d))

    def test_dataset(self):
        X_train, y_train, X_val, y_val = get_mnist(online=False)
        self.assertEqual(X_train.shape[1], X_val.shape[1])
        self.assertEqual(X_train.shape[0], y_train.shape[0])

    def test_minibatch(self):
        X_train, y_train, X_val, y_val = get_mnist(online=False)
        NN.minibatch(X_val, y_val)

    def test_train(self):
        X_train, y_train, X_val, y_val = get_mnist(online=False)
        nn = wrapper.init_nn(X_train.shape[1], 10, 32)
        nn.train(X_train , y_train, minibatch_size=200, epoch=10,
                 learning_rate=0.1
                )
        
    def test_trained(self):
        X_train, y_train, X_val, y_val = get_mnist(online=False)
        nn = wrapper.init_nn(X_train.shape[1], 10, 32)
        wrapper.load_nn(nn)
        from random import randint
        choice = randint(0, 100)
        result = nn.predict(X_val[choice])[0]
        answer = y_val[choice]
        self.assertEqual(result, answer)
        

if __name__ == '__main__':
    unittest.main()