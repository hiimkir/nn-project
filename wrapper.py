import NN
import numpy as np
import sys
from dataset import get_mnist
from matplotlib import pyplot as plt
import json

def init_nn(input_dim, output_nodes, hidden_nodes):
    '''
    Создаёт контейнер нейросети

    :param input_dim: К-во входов
    :param output_nodes: К-во выходов
    :param hidden_nodes: К-во нейронов на каждом скрытом слое
    :returns: Контейнер нейросети
    '''
    nn = NN.Container()
    nn.add_layer(NN.Layer(input_dim, hidden_nodes))
    nn.add_layer(NN.ReLU())
    nn.add_layer(NN.Layer(hidden_nodes, output_nodes))
    return nn

def load_nn(nn, file='layers.npz'):
    '''
    Загружает в НС коэффициенты из файла
    
    :param nn: Контейнер нейросети
    :param file: Файл с коэффициентами
    '''
    layers = np.load(file)
    nn.layers[0].W = layers['W1']
    nn.layers[0].b = layers['b1']
    nn.layers[2].W = layers['W2']
    nn.layers[2].b = layers['b2']

def save_nn(nn, file='layers.npz'):
    np.savez(file, W1=nn.layers[0].W, b1=nn.layers[0].b,
             W2=nn.layers[2].W, b2=nn.layers[2].b
        )

def predict(nn, X_val, y_val):
    '''
    Выбирает случайную картинку из датасета и определяет число на ней нарисованное
    
    :param nn: контейнер нейросети
    :param X_val: изображения из датасета
    :param y_val: тэги из датасета
    '''
    from random import randint
    choice = randint(0, 100)
    image = X_val[choice]
    result = nn.predict(image)[0]
    answer = y_val[choice]
    return image, result, answer

    
if __name__ == '__main__':

    # Конфиг
    iterations = 100
    learning_rate = 0.1
    hidden_nodes = 32

    X_train, y_train, X_val, y_val = get_mnist('--online' in sys.argv)
    
    input_dim = X_train.shape[1]
    output_nodes = 10

    nn = init_nn(input_dim, output_nodes, hidden_nodes)
    if '--load' in sys.argv:
        load_nn(nn)

    if '--save' in sys.argv:
        nn.train(X_train , y_train, minibatch_size=200, epoch=iterations,
                 learning_rate=learning_rate)
        save_nn(nn)
        
    image, result, answer = predict(nn, X_val, y_val)
    print(result)
    plt.imshow(image.reshape(28,28), cmap='gray')
    plt.show()