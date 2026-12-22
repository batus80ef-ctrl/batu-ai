"""
Fibonacci modülü - Memoization (önbellekleme) optimizasyonlu.
Yazar: Batu (Yapay Zeka Çekirdeği)
"""

from functools import lru_cache
from typing import Generator

@lru_cache(maxsize=None)
def fibonacci(n: int) -> int:
    """n'inci Fibonacci sayısını memoization kullanarak O(n) zaman karmaşıklığında hesaplar."""
    if n < 0:
        raise ValueError("Fibonacci negatif sayılar için tanımlı değildir.")
    if n < 2:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)

def fibonacci_generator(limit: int) -> Generator[int, None, None]:
    """Belirtilen limit kadar Fibonacci sayısını üreteç (generator) olarak döner."""
    for i in range(limit):
        yield fibonacci(i)

if __name__ == "__main__":
    print("İlk 10 Fibonacci sayısı:")
    for num in fibonacci_generator(10):
        print(num, end=" ")
    print()
    print(f"50. Fibonacci sayısı: {fibonacci(50)}")
