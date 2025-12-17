def get_mnist(online=True):
    '''
    Скачивает и загружает датасет MNIST при online=True
    Загружает из папки ./mnist/ при online=False
    
    :param online: флаг выбора онлайн/локальный датасет
    :type online: bool
    '''
    
    import gzip
    import numpy as np
    import os
    import struct

    from urllib.request import urlretrieve 

    def load_data(src, num_samples, online=True):
        if online:
            print("Downloading " + src)
            gzfname, h = urlretrieve(src, "./delete.me")
            print("Done.")
        else:
            gzfname = src
        try:
            with gzip.open(gzfname) as gz:
                n = struct.unpack("I", gz.read(4))
                # Read magic number.
                if n[0] != 0x3080000:
                    raise Exception("Invalid file: unexpected magic number.")
                # Read number of entries.
                n = struct.unpack(">I", gz.read(4))[0]
                if n != num_samples:
                    raise Exception(
                        "Invalid file: expected {0} entries.".format(num_samples)
                    )
                crow = struct.unpack(">I", gz.read(4))[0]
                ccol = struct.unpack(">I", gz.read(4))[0]
                if crow != 28 or ccol != 28:
                    raise Exception(
                        "Invalid file: expected 28 rows/cols per image."
                    )
                # Read data.
                res = np.frombuffer(
                    gz.read(num_samples * crow * ccol), dtype=np.uint8
                )
        finally:
            if online:
                os.remove(gzfname)
        return res.reshape((num_samples, crow, ccol)) / 256


    def load_labels(src, num_samples, online=True):
        if online:
            print("Downloading " + src)
            gzfname, h = urlretrieve(src, "./delete.me")
            print("Done.")
        else:
            gzfname = src
        try:
            with gzip.open(gzfname) as gz:
                n = struct.unpack("I", gz.read(4))
                # Read magic number.
                if n[0] != 0x1080000:
                    raise Exception("Invalid file: unexpected magic number.")
                # Read number of entries.
                n = struct.unpack(">I", gz.read(4))
                if n[0] != num_samples:
                    raise Exception(
                        "Invalid file: expected {0} rows.".format(num_samples)
                    )
                # Read labels.
                res = np.frombuffer(gz.read(num_samples), dtype=np.uint8)
        finally:
            if online:
                os.remove(gzfname)
        return res.reshape((num_samples))


    def try_download(data_source, label_source, num_samples, online=True):
        data = load_data(data_source, num_samples, online)
        labels = load_labels(label_source, num_samples, online)
        return data, labels
    
    server = 'https://raw.githubusercontent.com/fgnt/mnist/master' if online else 'mnist'
    
    url_train_image = f'{server}/train-images-idx3-ubyte.gz'
    url_train_labels = f'{server}/train-labels-idx1-ubyte.gz'
    num_train_samples = 60000

    train_features, train_labels = try_download(url_train_image, url_train_labels, num_train_samples, online)

    url_test_image = f'{server}/t10k-images-idx3-ubyte.gz'
    url_test_labels = f'{server}/t10k-labels-idx1-ubyte.gz'
    num_test_samples = 10000

    test_features, test_labels = try_download(url_test_image, url_test_labels, num_test_samples, online)
    
    train_features = train_features.reshape(60000, 784)
    test_features = test_features.reshape(10000, 784)

    train_features = train_features / 255.0
    test_features = test_features / 255.0

    return train_features, train_labels, test_features, test_labels