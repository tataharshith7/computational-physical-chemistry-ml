"""CPU only. Legacy select() calls never enumerate devices."""
import os


def threads():
    n = int(os.getenv('M14_THREADS', '8'))
    if not 1 <= n <= 8:
        raise ValueError('M14_THREADS must be between 1 and 8')
    return n


def select():
    return dict(device_type='cpu', num_threads=threads())


if __name__ == '__main__':
    print(select())
