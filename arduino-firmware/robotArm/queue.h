#ifndef QUEUE_H_
#define QUEUE_H_

// Fixed storage, including on AVR. The linker reports the full RAM budget.
template <typename Element, unsigned int Capacity> class Queue {
  static_assert(Capacity > 0, "Empty command queue");
public:
  bool push(const Element& elem) {
    if (count == Capacity) {
      return false;
    }
    data[(start + count) % Capacity] = elem;
    ++count;
    return true;
  }

  // The dispatcher checks isEmpty() first.
  Element pop() {
    unsigned int previous = start;
    start = (start + 1) % Capacity;
    --count;
    return data[previous];
  }

  void clear() { start = count = 0; }
  bool isEmpty() const { return count == 0; }

private:
  Element data[Capacity];
  unsigned int start = 0;
  unsigned int count = 0;
};

#endif
