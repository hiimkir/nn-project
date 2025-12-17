import numpy as np
np.random.seed(0)


class Layer():
    '''
    Представляет линейный слой

    :ivar in_size: К-во входов
    :type in_size: int
    :ivar out_size: К-во нейронов
    :type out_size: int
    '''
        
    def __init__(self, in_size, out_size):
        self.W = np.random.randn(in_size, out_size) * 0.01
        self.b = np.zeros((1, out_size))
        self.params = [self.W, self.b]
        self.gradW = None
        self.gradB = None
        self.gradInput = None        

    def forward(self, X):
        '''
        Результат работы слоя
        '''
        self.X = X
        self.output = np.dot(X, self.W) + self.b
        return self.output

    def backward(self, nextgrad):
        '''
        Часть процесса обучения, вычисляет градиент
        '''
        self.gradW = np.dot(self.X.T, nextgrad)
        self.gradB = np.sum(nextgrad, axis=0)
        self.gradInput = np.dot(nextgrad, self.W.T)
        return self.gradInput, [self.gradW, self.gradB]


class ReLU():
    '''
    Слой линейной активации
    Нужен для улучшения тренировки
    '''
    def __init__(self):
        self.params = []
        self.gradInput = None

    def forward(self, X):
        '''
        Результат работы слоя
        '''
        self.output = np.maximum(X, 0)
        return self.output

    def backward(self, nextgrad):
        '''
        Часть процесса обучения, вычисляет градиент
        '''
        self.gradInput = nextgrad.copy()
        self.gradInput[self.output <=0] = 0
        return self.gradInput, []


def softmax(x):
    '''
    Функция softmax
    Нужна для функции потери
    
    :param x: Вектор
    :type x: NDArray
    '''
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    out = exp_x / np.sum(exp_x, axis=1, keepdims=True)
    return out


class CrossEntropy:
    '''
    Функция потери вычисляет разницу вероятностных распределений
    '''
    def forward(self, X, y):
        self.m = y.shape[0]
        self.p = softmax(X)
        cross_entropy = -np.log(self.p[range(self.m), y])
        loss = cross_entropy[0] / self.m
        return loss

    def backward(self, X, y):
        y_idx = y.argmax()        
        grad = softmax(X)
        grad[range(self.m), y] -= 1
        grad /= self.m
        return grad


class Container():
    '''
    Контейнер нейросети

    :param layers: Список слоёв
    :type layers: list[NDArray]
    '''
    def __init__(self, lossfunc=CrossEntropy()):
        self.params = []
        self.layers = []
        self.loss_func = lossfunc
        self.grads = []

    def add_layer(self, layer):
        '''
        Добавляет слой
        '''
        self.layers.append(layer)
        self.params.append(layer.params)

    def forward(self, X):
        '''
        Выдаёт результат
        '''
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, nextgrad):
        '''
        Часть обучения - вычисляет градиент
        '''
        self.grads = []
        for layer in reversed(self.layers):
            nextgrad, grad = layer.backward(nextgrad)
            self.grads.append(grad)
        return self.grads

    def train_step(self, X, y):
        '''
        Шаг тренировки - проходит по нейросети и вычисляет потерю 
        '''
        out = self.forward(X)
        loss = self.loss_func.forward(out,y)
        nextgrad = self.loss_func.backward(out,y)
        l2 = self.backward(nextgrad)
        return loss, l2

    def predict(self, X):
        '''
        Получает наиболее вероятное число изображённое на слайде
        
        :param X: Изображение
        '''
        X = self.forward(X)
        return np.argmax(X, axis=1)

    def update_params(self, velocity, params, grads, learning_rate=0.01):
        for v, p, g, in zip(velocity, params, reversed(grads)):
            for i in range(len(g)):
                v[i] = 0.9 * v[i] + learning_rate * g[i]
                p[i] -= v[i]


    def train(self, X, y, minibatch_size, epoch, learning_rate):
        '''
        Тренирует нейросеть

        :param X: Изображения
        :param y: Ответы на изображения
        :param minibatch_size: По сколько разбить датасет
        :param epoch: К-во эпох
        :param learning_rate: Шаг модификации коэффициентов
        '''
        minibatches = minibatch(X, y, minibatch_size)

        for i in range(epoch):
            loss_batch = []
            velocity = []
            for param_layer in self.params:
                p = [np.zeros_like(param) for param in list(param_layer)]
                velocity.append(p)

            for X_mini, y_mini in minibatches:
                loss, grads = self.train_step(X_mini, y_mini)
                loss_batch.append(loss)
                self.update_params(velocity, self.params, grads, learning_rate=learning_rate)


def minibatch(X, y, minibatch_size):
    '''
    Разбивает датасет
    
    :param X: Изображения
    :param y: Ответы
    :param minibatch_size: К-во разбиений
    '''
    n = X.shape[0]
    minibatches = []
    permutation = np.random.permutation(X.shape[0])
    X = X[permutation]
    y = y[permutation]
    for i in range(0, n , minibatch_size):
        X_batch = X[i:i + minibatch_size, :]
        y_batch = y[i:i + minibatch_size, ]
        minibatches.append((X_batch, y_batch))
    return minibatches