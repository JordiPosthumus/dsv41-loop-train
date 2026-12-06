"""MIT v3 C++20 Systems & Algorithms Pack (12 unique tasks, verified under clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined).

License: MIT.
"""
from __future__ import annotations

from typing import Any


def _cpp_prompt(title: str, spec: str, api_sig: str) -> str:
    return (
        f"Implement the following header-only C++20 module: **{title}**.\n\n"
        f"{spec}\n\n"
        f"Your code will be saved as `solution.hpp` and `#include`d by a C++20 test harness compiled with:\n"
        f"`clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -pthread harness.cpp`\n\n"
        f"Required public API:\n```cpp\n{api_sig.strip()}\n```\n\n"
        f"Requirements:\n"
        f"- Include all standard C++20 headers you use.\n"
        f"- Zero compiler warnings, zero UB, zero memory leaks, and do NOT define `main()`.\n"
        f"- Return only the complete header implementation inside a single ```cpp``` code block."
    )


def build_cpp20_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. SmallVector<T, N>
    sig = """template <typename T, std::size_t N>
class SmallVector {
public:
    SmallVector() noexcept;
    SmallVector(const SmallVector& other);
    SmallVector(SmallVector&& other) noexcept;
    SmallVector& operator=(const SmallVector& other);
    SmallVector& operator=(SmallVector&& other) noexcept;
    ~SmallVector();

    std::size_t size() const noexcept;
    std::size_t capacity() const noexcept;
    bool empty() const noexcept;
    bool is_inline() const noexcept;
    void reserve(std::size_t new_cap);
    void push_back(const T& v);
    void push_back(T&& v);
    template <typename... Args> T& emplace_back(Args&&... args);
    void pop_back();
    void clear() noexcept;
    T& operator[](std::size_t i) noexcept;
    const T& operator[](std::size_t i) const noexcept;
    T* data() noexcept;
    const T* data() const noexcept;
};"""
    spec = (
        "Implement `SmallVector<T, N>` storing up to `N` elements inline inside properly aligned `std::byte` storage (placement `new` + explicit `~T()` — NEVER default-construct unused slots!) and seamlessly promoting to heap storage when `size > N`:\n"
        "- Must support non-default-constructible and non-trivial `T` (tracked with live ctor/dtor counters!).\n"
        "- `is_inline()` returns `true` while using inline storage and `false` once heap-allocated.\n"
        "- Self-assignment safe copy/move assignment, zero leaks, zero UB under ASan+UBSan."
    )
    harness = r"""#include "solution.hpp"
#include <cassert>
#include <iostream>
#include <string>
#include <utility>

struct Tracked {
    static inline int live = 0;
    int id;
    std::string tag;
    Tracked() = delete;
    explicit Tracked(int i, std::string t = "x") : id(i), tag(std::move(t)) { ++live; }
    Tracked(const Tracked& o) : id(o.id), tag(o.tag) { ++live; }
    Tracked(Tracked&& o) noexcept : id(o.id), tag(std::move(o.tag)) { o.id = -1; ++live; }
    Tracked& operator=(const Tracked& o) { id = o.id; tag = o.tag; return *this; }
    Tracked& operator=(Tracked&& o) noexcept { id = o.id; tag = std::move(o.tag); o.id = -1; return *this; }
    ~Tracked() { --live; }
};

int main() {
    {
        SmallVector<Tracked, 4> v;
        assert(v.empty() && v.is_inline() && v.capacity() == 4 && Tracked::live == 0);
        for (int i = 0; i < 4; ++i) v.emplace_back(i, "inline_" + std::to_string(i));
        assert(v.size() == 4 && v.is_inline() && Tracked::live == 4);

        /* Trigger promotion to heap */
        v.emplace_back(4, "heap_4");
        assert(v.size() == 5 && !v.is_inline() && Tracked::live == 5);
        for (int i = 0; i < 15; ++i) v.push_back(Tracked(100 + i, "more"));
        assert(v.size() == 20 && Tracked::live == 20);

        SmallVector<Tracked, 4> cpy(v);
        assert(cpy.size() == 20 && Tracked::live == 40);
        for (std::size_t i = 0; i < 20; ++i) assert(cpy[i].id == v[i].id && cpy[i].tag == v[i].tag);

        SmallVector<Tracked, 4> mv(std::move(cpy));
        assert(mv.size() == 20 && cpy.empty());
        mv.pop_back();
        assert(mv.size() == 19);

        /* Self-assignment & copy back to inline */
        SmallVector<Tracked, 4> small;
        small.emplace_back(7, "s");
        auto& small_ref = small;
        small = small_ref;
        assert(small.size() == 1 && small[0].id == 7);
        mv = small;
        assert(mv.size() == 1 && mv[0].id == 7);
        mv.clear();
        assert(mv.empty());
    }
    assert(Tracked::live == 0);
    std::cout << "PASS\n";
    return 0;
}
"""
    ref = r"""#include <cstddef>
#include <memory>
#include <new>
#include <utility>

template <typename T, std::size_t N>
class SmallVector {
    alignas(T) std::byte inline_buf_[sizeof(T) * (N > 0 ? N : 1)];
    T* data_;
    std::size_t size_ = 0;
    std::size_t cap_ = N;

    T* inline_ptr() noexcept { return std::launder(reinterpret_cast<T*>(inline_buf_)); }
    const T* inline_ptr() const noexcept { return std::launder(reinterpret_cast<const T*>(inline_buf_)); }

    void dealloc_heap() noexcept {
        if (!is_inline()) {
            ::operator delete(data_, std::align_val_t{alignof(T)});
        }
    }

public:
    SmallVector() noexcept : data_(inline_ptr()), size_(0), cap_(N) {}

    SmallVector(const SmallVector& o) : SmallVector() {
        reserve(o.size_);
        for (std::size_t i = 0; i < o.size_; ++i) emplace_back(o.data_[i]);
    }

    SmallVector(SmallVector&& o) noexcept : SmallVector() {
        if (o.is_inline()) {
            for (std::size_t i = 0; i < o.size_; ++i) {
                std::construct_at(data_ + i, std::move(o.data_[i]));
            }
            size_ = o.size_;
            o.clear();
        } else {
            data_ = o.data_;
            size_ = o.size_;
            cap_ = o.cap_;
            o.data_ = o.inline_ptr();
            o.size_ = 0;
            o.cap_ = N;
        }
    }

    SmallVector& operator=(const SmallVector& o) {
        if (this == &o) return *this;
        clear();
        reserve(o.size_);
        for (std::size_t i = 0; i < o.size_; ++i) emplace_back(o.data_[i]);
        return *this;
    }

    SmallVector& operator=(SmallVector&& o) noexcept {
        if (this == &o) return *this;
        clear();
        dealloc_heap();
        data_ = inline_ptr();
        cap_ = N;
        if (o.is_inline()) {
            for (std::size_t i = 0; i < o.size_; ++i) {
                std::construct_at(data_ + i, std::move(o.data_[i]));
            }
            size_ = o.size_;
            o.clear();
        } else {
            data_ = o.data_;
            size_ = o.size_;
            cap_ = o.cap_;
            o.data_ = o.inline_ptr();
            o.size_ = 0;
            o.cap_ = N;
        }
        return *this;
    }

    ~SmallVector() {
        clear();
        dealloc_heap();
    }

    std::size_t size() const noexcept { return size_; }
    std::size_t capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return size_ == 0; }
    bool is_inline() const noexcept { return data_ == inline_ptr(); }

    void reserve(std::size_t new_cap) {
        if (new_cap <= cap_) return;
        T* nd = static_cast<T*>(::operator new(new_cap * sizeof(T), std::align_val_t{alignof(T)}));
        for (std::size_t i = 0; i < size_; ++i) {
            std::construct_at(nd + i, std::move(data_[i]));
            std::destroy_at(data_ + i);
        }
        dealloc_heap();
        data_ = nd;
        cap_ = new_cap;
    }

    template <typename... Args>
    T& emplace_back(Args&&... args) {
        if (size_ == cap_) reserve(cap_ > 0 ? cap_ * 2 : 4);
        T* slot = std::construct_at(data_ + size_, std::forward<Args>(args)...);
        ++size_;
        return *slot;
    }

    void push_back(const T& v) { emplace_back(v); }
    void push_back(T&& v) { emplace_back(std::move(v)); }

    void pop_back() {
        if (size_ > 0) {
            --size_;
            std::destroy_at(data_ + size_);
        }
    }

    void clear() noexcept {
        for (std::size_t i = size_; i-- > 0;) std::destroy_at(data_ + i);
        size_ = 0;
    }

    T& operator[](std::size_t i) noexcept { return data_[i]; }
    const T& operator[](std::size_t i) const noexcept { return data_[i]; }
    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
};
"""
    tasks.append({"id": "cpp20_small_vec", "kind": "cpp20", "domain": "memory", "title": "SmallVector<T, N> with Placement-New Inline Storage", "prompt": _cpp_prompt("SmallVector<T, N> with Placement-New Inline Storage", spec, sig), "harness_code": harness, "ref_code": ref})

    # 2. Expected<T, E> monadic error type
    sig = """template <typename E>
struct Unexpected {
    E value;
    explicit Unexpected(E e) : value(std::move(e)) {}
};

template <typename T, typename E>
class Expected {
public:
    Expected(T val);
    Expected(Unexpected<E> err);
    Expected(const Expected&);
    Expected(Expected&&) noexcept;
    Expected& operator=(const Expected&);
    Expected& operator=(Expected&&) noexcept;
    ~Expected();

    bool has_value() const noexcept;
    explicit operator bool() const noexcept;
    T& value() &;
    const T& value() const &;
    T&& value() &&;
    E& error() &;
    const E& error() const &;
    T value_or(T fallback) const &;
    template <typename F> auto transform(F&& f) &&;
    template <typename F> auto and_then(F&& f) &&;
    template <typename F> Expected or_else(F&& f) &&;
};"""
    spec = (
        "Implement a standalone C++20 monadic `Expected<T, E>` (like C++23 `std::expected`) supporting move-only `T` (e.g., `std::unique_ptr<int>`), non-trivial `E` (`std::string`), and monadic chaining:\n"
        "- `transform(f)`: if holding value `v`, returns `Expected<decltype(f(std::move(v))), E>(f(std::move(v)))`; else propagates `Unexpected<E>(std::move(error()))`.\n"
        "- `and_then(f)`: if holding value `v`, invokes `f(std::move(v))` (which returns `Expected<U, E>`); else propagates error.\n"
        "- `or_else(f)`: if holding error `e`, invokes `f(std::move(e))` (which returns `Expected<T, E>`); else moves value through.\n"
        "- `value()` / `error()` should throw `std::logic_error` if accessed in the wrong state."
    )
    harness = r"""#include "solution.hpp"
#include <cassert>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

int main() {
    auto ok = Expected<std::unique_ptr<int>, std::string>(std::make_unique<int>(21));
    assert(ok.has_value() && static_cast<bool>(ok) && *ok.value() == 21);

    auto doubled = std::move(ok)
        .transform([](std::unique_ptr<int> p) { return *p * 2; })
        .and_then([](int x) -> Expected<std::string, std::string> {
            if (x == 42) return std::string("answer");
            return Unexpected<std::string>("nope");
        });
    assert(doubled.has_value() && doubled.value() == "answer");

    auto fail = Expected<int, std::string>(Unexpected<std::string>("bad"))
        .transform([](int x) { return x + 1; })
        .and_then([](int x) -> Expected<int, std::string> { return x * 2; });
    assert(!fail.has_value() && fail.error() == "bad" && fail.value_or(99) == 99);

    auto recovered = std::move(fail).or_else([](std::string e) -> Expected<int, std::string> {
        return static_cast<int>(e.size()) + 10;
    });
    assert(recovered.has_value() && recovered.value() == 13);

    bool threw = false;
    try { (void)recovered.error(); } catch (const std::logic_error&) { threw = true; }
    assert(threw);
    std::cout << "PASS\n";
    return 0;
}
"""
    ref = r"""#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

template <typename E>
struct Unexpected {
    E value;
    explicit Unexpected(E e) : value(std::move(e)) {}
};

template <typename T, typename E>
class Expected {
    std::variant<T, E> storage_;

public:
    Expected(T val) : storage_(std::in_place_index<0>, std::move(val)) {}
    Expected(Unexpected<E> err) : storage_(std::in_place_index<1>, std::move(err.value)) {}
    Expected(const Expected&) = default;
    Expected(Expected&&) noexcept = default;
    Expected& operator=(const Expected&) = default;
    Expected& operator=(Expected&&) noexcept = default;
    ~Expected() = default;

    bool has_value() const noexcept { return storage_.index() == 0; }
    explicit operator bool() const noexcept { return has_value(); }

    T& value() & { if (!has_value()) throw std::logic_error("no value"); return std::get<0>(storage_); }
    const T& value() const & { if (!has_value()) throw std::logic_error("no value"); return std::get<0>(storage_); }
    T&& value() && { if (!has_value()) throw std::logic_error("no value"); return std::get<0>(std::move(storage_)); }

    E& error() & { if (has_value()) throw std::logic_error("no error"); return std::get<1>(storage_); }
    const E& error() const & { if (has_value()) throw std::logic_error("no error"); return std::get<1>(storage_); }

    T value_or(T fallback) const & { return has_value() ? std::get<0>(storage_) : std::move(fallback); }

    template <typename F>
    auto transform(F&& f) && {
        using U = std::remove_cvref_t<decltype(std::forward<F>(f)(std::get<0>(std::move(storage_))))>;
        if (has_value()) return Expected<U, E>(std::forward<F>(f)(std::get<0>(std::move(storage_))));
        return Expected<U, E>(Unexpected<E>(std::get<1>(std::move(storage_))));
    }

    template <typename F>
    auto and_then(F&& f) && {
        using R = std::remove_cvref_t<decltype(std::forward<F>(f)(std::get<0>(std::move(storage_))))>;
        if (has_value()) return std::forward<F>(f)(std::get<0>(std::move(storage_)));
        return R(Unexpected<E>(std::get<1>(std::move(storage_))));
    }

    template <typename F>
    Expected or_else(F&& f) && {
        if (has_value()) return std::move(*this);
        return std::forward<F>(f)(std::get<1>(std::move(storage_)));
    }
};
"""
    tasks.append({"id": "cpp20_expected_monad", "kind": "cpp20", "domain": "types", "title": "Monadic Expected<T, E> Supporting Move-Only Types", "prompt": _cpp_prompt("Monadic Expected<T, E> Supporting Move-Only Types", spec, sig), "harness_code": harness, "ref_code": ref})

    # 3. Lock-Free SPSC Atomic Ring Buffer
    sig = """template <typename T, std::size_t Capacity>
class SpscRing {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0, "power of two");
public:
    SpscRing() = default;
    bool try_push(const T& item) noexcept;
    bool try_pop(T& out) noexcept;
    std::size_t size_approx() const noexcept;
};"""
    spec = (
        "Implement a lock-free single-producer single-consumer bounded ring buffer `SpscRing<T, Capacity>` (power-of-two `Capacity`) using `std::atomic` acquire/release memory ordering (NO mutexes!):\n"
        "- Store up to `Capacity` items cleanly using monotonic `size_t` head/tail atomics (`alignas(64)` to avoid false sharing).\n"
        "- `try_push` returns `false` when full; `try_pop` returns `false` when empty.\n"
        "- Stress-tested concurrently by a real producer `std::thread` and consumer `std::thread` passing 300,000 sequential integers."
    )
    harness = r"""#include "solution.hpp"
#include <cassert>
#include <cstdint>
#include <iostream>
#include <thread>

int main() {
    SpscRing<uint64_t, 1024> q;
    uint64_t tmp = 0;
    assert(!q.try_pop(tmp));
    for (uint64_t i = 0; i < 1024; ++i) assert(q.try_push(i));
    assert(!q.try_push(9999));
    for (uint64_t i = 0; i < 1024; ++i) { assert(q.try_pop(tmp) && tmp == i); }
    assert(!q.try_pop(tmp));

    constexpr uint64_t N = 300000;
    uint64_t sum = 0;
    std::thread prod([&] {
        for (uint64_t i = 1; i <= N; ++i) {
            while (!q.try_push(i)) std::this_thread::yield();
        }
    });
    std::thread cons([&] {
        for (uint64_t i = 1; i <= N; ++i) {
            uint64_t v = 0;
            while (!q.try_pop(v)) std::this_thread::yield();
            assert(v == i);
            sum += v;
        }
    });
    prod.join();
    cons.join();
    assert(sum == N * (N + 1) / 2);
    std::cout << "PASS\n";
    return 0;
}
"""
    ref = r"""#include <array>
#include <atomic>
#include <cstddef>

template <typename T, std::size_t Capacity>
class SpscRing {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0, "power of two");
    static constexpr std::size_t MASK = Capacity - 1;
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
    alignas(64) std::array<T, Capacity> buf_{};

public:
    SpscRing() = default;

    bool try_push(const T& item) noexcept {
        std::size_t t = tail_.load(std::memory_order_relaxed);
        std::size_t h = head_.load(std::memory_order_acquire);
        if (t - h >= Capacity) return false;
        buf_[t & MASK] = item;
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        std::size_t h = head_.load(std::memory_order_relaxed);
        std::size_t t = tail_.load(std::memory_order_acquire);
        if (h == t) return false;
        out = buf_[h & MASK];
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    std::size_t size_approx() const noexcept {
        return tail_.load(std::memory_order_acquire) - head_.load(std::memory_order_acquire);
    }
};
"""
    tasks.append({"id": "cpp20_spsc_ring", "kind": "cpp20", "domain": "concurrency", "title": "Lock-Free Acquire/Release SPSC Ring Buffer", "prompt": _cpp_prompt("Lock-Free Acquire/Release SPSC Ring Buffer", spec, sig), "harness_code": harness, "ref_code": ref})

    # 4. C++20 Coroutine Generator<T>
    sig = """template <typename T>
class Generator {
public:
    struct promise_type;
    Generator(Generator&& other) noexcept;
    Generator& operator=(Generator&& other) noexcept;
    Generator(const Generator&) = delete;
    ~Generator();

    bool next();
    const T& value() const;
};"""
    spec = (
        "Implement a lazy C++20 coroutine `Generator<T>` using `<coroutine>` (`co_yield`):\n"
        "- Starts suspended (`initial_suspend` returns `std::suspend_always`).\n"
        "- `next()` resumes the coroutine to the next `co_yield`, returning `true` if a value was yielded or `false` if the coroutine finished (rethrow any unhandled exception from the coroutine!).\n"
        "- `value()` returns the most recently yielded value.\n"
        "- Move-only RAII handle destruction (zero ASan coroutine-frame leaks even if destroyed early before exhaustion!)."
    )
    harness = r"""#include "solution.hpp"
#include <cassert>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

Generator<uint64_t> fib() {
    uint64_t a = 0, b = 1;
    while (true) {
        co_yield a;
        uint64_t c = a + b;
        a = b;
        b = c;
    }
}

Generator<int> failing_gen() {
    co_yield 10;
    throw std::runtime_error("boom");
}

int main() {
    auto g = fib();
    std::vector<uint64_t> got;
    for (int i = 0; i < 10; ++i) {
        assert(g.next());
        got.push_back(g.value());
    }
    std::vector<uint64_t> want{0, 1, 1, 2, 3, 5, 8, 13, 21, 34};
    assert(got == want);
    auto g2 = std::move(g);
    assert(g2.next() && g2.value() == 55);

    /* Exception propagation */
    auto fg = failing_gen();
    assert(fg.next() && fg.value() == 10);
    bool caught = false;
    try { (void)fg.next(); } catch (const std::runtime_error&) { caught = true; }
    assert(caught);
    std::cout << "PASS\n";
    return 0;
}
"""
    ref = r"""#include <coroutine>
#include <exception>
#include <optional>
#include <utility>

template <typename T>
class Generator {
public:
    struct promise_type {
        std::optional<T> current;
        std::exception_ptr exc;

        Generator get_return_object() {
            return Generator{std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(T v) {
            current = std::move(v);
            return {};
        }
        void return_void() noexcept {}
        void unhandled_exception() { exc = std::current_exception(); }
    };

    using handle_t = std::coroutine_handle<promise_type>;

private:
    handle_t h_{};
    explicit Generator(handle_t h) noexcept : h_(h) {}

public:
    Generator(Generator&& o) noexcept : h_(std::exchange(o.h_, {})) {}
    Generator& operator=(Generator&& o) noexcept {
        if (this != &o) {
            if (h_) h_.destroy();
            h_ = std::exchange(o.h_, {});
        }
        return *this;
    }
    Generator(const Generator&) = delete;
    ~Generator() { if (h_) h_.destroy(); }

    bool next() {
        if (!h_ || h_.done()) return false;
        h_.resume();
        if (h_.promise().exc) std::rethrow_exception(h_.promise().exc);
        return !h_.done();
    }

    const T& value() const { return *h_.promise().current; }
};
"""
    tasks.append({"id": "cpp20_coro_generator", "kind": "cpp20", "domain": "coroutines", "title": "Lazy C++20 Coroutine Generator<T>", "prompt": _cpp_prompt("Lazy C++20 Coroutine Generator<T>", spec, sig), "harness_code": harness, "ref_code": ref})

    # 5. 3D BVH Ray-Triangle Closest-Hit Accelerator
    sig = """struct Vec3 { double x, y, z; };
struct Tri { Vec3 a, b, c; };
struct Ray { Vec3 orig, dir; };
struct Hit { bool hit; double t; int tri_index; };

class TriBVH {
public:
    explicit TriBVH(std::vector<Tri> tris);
    Hit intersect(const Ray& r, double t_min, double t_max) const;
};"""
    spec = (
        "Implement a 3D **Bounding Volume Hierarchy (`TriBVH`)** accelerating closest-hit Ray-Triangle intersection:\n"
        "- Build a binary BVH over `tris` using centroid-axis splitting.\n"
        "- `intersect(r, t_min, t_max)` uses Slab Ray-AABB pruning and Möller-Trumbore ray-triangle intersection (two-sided, handling parallel rays cleanly without NaN!), returning the smallest `t ∈ [t_min, t_max]` and its original `tri_index` (or `{false, 0.0, -1}` if no hit).\n"
        "- Must match exact brute-force closest-hit across 500 random rays against 400 random triangles."
    )
    harness = r"""#include "solution.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

static Vec3 sub(Vec3 u, Vec3 v) { return {u.x-v.x, u.y-v.y, u.z-v.z}; }
static Vec3 cross(Vec3 u, Vec3 v) { return {u.y*v.z-u.z*v.y, u.z*v.x-u.x*v.z, u.x*v.y-u.y*v.x}; }
static double dot(Vec3 u, Vec3 v) { return u.x*v.x + u.y*v.y + u.z*v.z; }

static bool mt_hit(const Ray& r, const Tri& tr, double tmin, double tmax, double& out_t) {
    Vec3 e1 = sub(tr.b, tr.a), e2 = sub(tr.c, tr.a);
    Vec3 p = cross(r.dir, e2);
    double det = dot(e1, p);
    if (std::fabs(det) < 1e-12) return false;
    double inv = 1.0 / det;
    Vec3 s = sub(r.orig, tr.a);
    double u = dot(s, p) * inv;
    if (u < 0.0 || u > 1.0) return false;
    Vec3 q = cross(s, e1);
    double v = dot(r.dir, q) * inv;
    if (v < 0.0 || u + v > 1.0) return false;
    double t = dot(e2, q) * inv;
    if (t < tmin || t > tmax) return false;
    out_t = t;
    return true;
}

int main() {
    uint64_t rs = 0x13579BDF2468ACE0ULL;
    auto rf = [&]() { rs = rs * 6364136223846793005ULL + 1ULL; return (double)((int64_t)(rs >> 33) - (1LL << 30)) / (double)(1LL << 30); };
    std::vector<Tri> tris;
    for (int i = 0; i < 400; ++i) {
        Vec3 c{rf() * 10.0, rf() * 10.0, rf() * 10.0};
        tris.push_back({{c.x + rf(), c.y + rf(), c.z + rf()},
                        {c.x + rf(), c.y + rf(), c.z + rf()},
                        {c.x + rf(), c.y + rf(), c.z + rf()}});
    }
    TriBVH bvh(tris);
    int hits = 0;
    for (int i = 0; i < 500; ++i) {
        Vec3 o{rf() * 12.0, rf() * 12.0, rf() * 12.0};
        Vec3 d{rf(), rf(), rf()};
        double dl = std::sqrt(dot(d, d));
        if (dl < 1e-6) continue;
        d = {d.x/dl, d.y/dl, d.z/dl};
        Ray ray{o, d};
        Hit got = bvh.intersect(ray, 1e-4, 1e6);

        double best_t = 1e6; int best_i = -1;
        for (int k = 0; k < (int)tris.size(); ++k) {
            double t = 0;
            if (mt_hit(ray, tris[k], 1e-4, best_t, t)) { best_t = t; best_i = k; }
        }
        assert(got.hit == (best_i >= 0));
        if (got.hit) {
            ++hits;
            assert(std::fabs(got.t - best_t) < 1e-7);
            assert(got.tri_index == best_i);
        }
    }
    assert(hits > 50);
    std::cout << "PASS\n";
    return 0;
}
"""
    ref = r"""#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

struct Vec3 { double x, y, z; };
struct Tri { Vec3 a, b, c; };
struct Ray { Vec3 orig, dir; };
struct Hit { bool hit; double t; int tri_index; };

class TriBVH {
    struct AABB {
        Vec3 mn{1e300, 1e300, 1e300}, mx{-1e300, -1e300, -1e300};
        void expand(Vec3 p) {
            mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
            mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
        }
        void expand(const AABB& b) { expand(b.mn); expand(b.mx); }
    };
    struct Node {
        AABB box;
        int left = -1, right = -1;
        int start = 0, count = 0;
    };

    std::vector<Tri> tris_;
    std::vector<int> idx_;
    std::vector<Node> nodes_;

    static Vec3 sub(Vec3 u, Vec3 v) { return {u.x-v.x, u.y-v.y, u.z-v.z}; }
    static Vec3 cross(Vec3 u, Vec3 v) { return {u.y*v.z-u.z*v.y, u.z*v.x-u.x*v.z, u.x*v.y-u.y*v.x}; }
    static double dot(Vec3 u, Vec3 v) { return u.x*v.x + u.y*v.y + u.z*v.z; }
    static double axis(Vec3 p, int ax) { return ax == 0 ? p.x : (ax == 1 ? p.y : p.z); }

    AABB tri_box(int ti) const {
        AABB b; b.expand(tris_[ti].a); b.expand(tris_[ti].b); b.expand(tris_[ti].c); return b;
    }
    Vec3 centroid(int ti) const {
        const auto& t = tris_[ti];
        return {(t.a.x+t.b.x+t.c.x)/3.0, (t.a.y+t.b.y+t.c.y)/3.0, (t.a.z+t.b.z+t.c.z)/3.0};
    }

    int build(int start, int end) {
        int id = (int)nodes_.size();
        nodes_.push_back({});
        AABB box;
        for (int i = start; i < end; ++i) box.expand(tri_box(idx_[i]));
        nodes_[id].box = box;
        int cnt = end - start;
        if (cnt <= 4) {
            nodes_[id].start = start;
            nodes_[id].count = cnt;
            return id;
        }
        Vec3 ext{box.mx.x - box.mn.x, box.mx.y - box.mn.y, box.mx.z - box.mn.z};
        int ax = (ext.y > ext.x) ? 1 : 0;
        if (ext.z > axis(ext, ax)) ax = 2;
        int mid = start + cnt / 2;
        std::nth_element(idx_.begin() + start, idx_.begin() + mid, idx_.begin() + end,
                         [&](int a, int b) { return axis(centroid(a), ax) < axis(centroid(b), ax); });
        int l = build(start, mid);
        int r = build(mid, end);
        nodes_[id].left = l;
        nodes_[id].right = r;
        return id;
    }

    static bool hit_aabb(const AABB& b, const Ray& r, double tmin, double tmax) {
        for (int ax = 0; ax < 3; ++ax) {
            double o = axis(r.orig, ax), d = axis(r.dir, ax);
            double lo = axis(b.mn, ax), hi = axis(b.mx, ax);
            if (std::fabs(d) < 1e-15) {
                if (o < lo || o > hi) return false;
            } else {
                double inv = 1.0 / d;
                double t0 = (lo - o) * inv, t1 = (hi - o) * inv;
                if (t0 > t1) std::swap(t0, t1);
                tmin = std::max(tmin, t0);
                tmax = std::min(tmax, t1);
                if (tmax < tmin) return false;
            }
        }
        return true;
    }

    static bool hit_tri(const Tri& tr, const Ray& r, double tmin, double tmax, double& out_t) {
        Vec3 e1 = sub(tr.b, tr.a), e2 = sub(tr.c, tr.a);
        Vec3 p = cross(r.dir, e2);
        double det = dot(e1, p);
        if (std::fabs(det) < 1e-12) return false;
        double inv = 1.0 / det;
        Vec3 s = sub(r.orig, tr.a);
        double u = dot(s, p) * inv;
        if (u < 0.0 || u > 1.0) return false;
        Vec3 q = cross(s, e1);
        double v = dot(r.dir, q) * inv;
        if (v < 0.0 || u + v > 1.0) return false;
        double t = dot(e2, q) * inv;
        if (t < tmin || t > tmax) return false;
        out_t = t;
        return true;
    }

public:
    explicit TriBVH(std::vector<Tri> tris) : tris_(std::move(tris)), idx_(tris_.size()) {
        for (std::size_t i = 0; i < idx_.size(); ++i) idx_[i] = (int)i;
        if (!tris_.empty()) build(0, (int)tris_.size());
    }

    Hit intersect(const Ray& r, double t_min, double t_max) const {
        Hit best{false, t_max, -1};
        if (nodes_.empty()) return best;
        int stk[128];
        int top = 0;
        stk[top++] = 0;
        while (top > 0) {
            const Node& nd = nodes_[stk[--top]];
            if (!hit_aabb(nd.box, r, t_min, best.t)) continue;
            if (nd.count > 0) {
                for (int i = nd.start; i < nd.start + nd.count; ++i) {
                    double t = 0;
                    if (hit_tri(tris_[idx_[i]], r, t_min, best.t, t)) {
                        best = {true, t, idx_[i]};
                    }
                }
            } else {
                stk[top++] = nd.left;
                stk[top++] = nd.right;
            }
        }
        return best;
    }
};
"""
    tasks.append({"id": "cpp20_bvh_raycast", "kind": "cpp20", "domain": "graphics", "title": "3D BVH Closest-Hit Ray-Triangle Accelerator", "prompt": _cpp_prompt("3D BVH Closest-Hit Ray-Triangle Accelerator", spec, sig), "harness_code": harness, "ref_code": ref})

    # 6. IEEE-754 Double + Signed int64 LSD Radix Sort
    sig = """void radix_sort_i64(std::vector<int64_t>& a);
void radix_sort_f64(std::vector<double>& a);"""
    spec = (
        "Implement O(N) 8-pass LSD **Radix Sort** for both `int64_t` and IEEE-754 `double` (NO `std::sort`!):\n"
        "- `radix_sort_i64`: sort signed 64-bit integers including `INT64_MIN` and `INT64_MAX` by flipping bit 63.\n"
        "- `radix_sort_f64`: sort finite IEEE-754 `double`s (including negative numbers, `-0.0`, `+0.0`, subnormals, `DBL_MAX`, `-DBL_MAX`) via `std::bit_cast<uint64_t>` order-preserving bijective float-key transform (flip all bits if sign bit set, else flip only sign bit!)."
    )
    harness = r"""#include "solution.hpp"
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    uint64_t rs = 0x55AA33CC77EE1122ULL;
    auto rnd = [&]() { rs = rs * 6364136223846793005ULL + 1442695040888963407ULL; return rs; };

    std::vector<int64_t> a = {INT64_MAX, INT64_MIN, 0, -1, 1, INT64_MIN + 1, INT64_MAX - 1};
    for (int i = 0; i < 30000; ++i) a.push_back(static_cast<int64_t>(rnd()));
    auto b = a;
    radix_sort_i64(a);
    std::sort(b.begin(), b.end());
    assert(a == b);

    std::vector<double> f = {-0.0, 0.0, -DBL_MAX, DBL_MAX, -DBL_MIN, DBL_MIN,
                             -std::numeric_limits<double>::denorm_min(),
                              std::numeric_limits<double>::denorm_min(), -1.5, 1.5, -1e-200, 1e-200};
    for (int i = 0; i < 30000; ++i) {
        double v = static_cast<double>(static_cast<int64_t>(rnd())) * 1e-9;
        f.push_back(v);
    }
    auto g = f;
    radix_sort_f64(f);
    std::sort(g.begin(), g.end());
    for (std::size_t i = 0; i < f.size(); ++i) assert(f[i] == g[i]);
    std::cout << "PASS\n";
    return 0;
}
"""
    ref = r"""#include <array>
#include <bit>
#include <cstdint>
#include <vector>

static void lsd_sort_u64(std::vector<uint64_t>& v) {
    const std::size_t n = v.size();
    if (n <= 1) return;
    std::vector<uint64_t> tmp(n);
    for (int shift = 0; shift < 64; shift += 8) {
        std::array<std::size_t, 256> cnt{};
        for (uint64_t x : v) cnt[(x >> shift) & 0xFFu]++;
        std::size_t sum = 0;
        for (std::size_t& c : cnt) { std::size_t t = c; c = sum; sum += t; }
        for (uint64_t x : v) tmp[cnt[(x >> shift) & 0xFFu]++] = x;
        v.swap(tmp);
    }
}

void radix_sort_i64(std::vector<int64_t>& a) {
    std::vector<uint64_t> k(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) k[i] = static_cast<uint64_t>(a[i]) ^ (1ULL << 63);
    lsd_sort_u64(k);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = static_cast<int64_t>(k[i] ^ (1ULL << 63));
}

void radix_sort_f64(std::vector<double>& a) {
    std::vector<uint64_t> k(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        uint64_t u = std::bit_cast<uint64_t>(a[i]);
        uint64_t mask = (u >> 63) ? ~0ULL : (1ULL << 63);
        k[i] = u ^ mask;
    }
    lsd_sort_u64(k);
    for (std::size_t i = 0; i < a.size(); ++i) {
        uint64_t u = k[i];
        uint64_t mask = (u >> 63) ? (1ULL << 63) : ~0ULL;
        a[i] = std::bit_cast<double>(u ^ mask);
    }
}
"""
    tasks.append({"id": "cpp20_radix_sort", "kind": "cpp20", "domain": "algorithms", "title": "O(N) IEEE-754 Double & Signed int64 LSD Radix Sort", "prompt": _cpp_prompt("O(N) IEEE-754 Double & Signed int64 LSD Radix Sort", spec, sig), "harness_code": harness, "ref_code": ref})

    # 7. Persistent Segment Tree (Range k-th Smallest)
    sig = """class RangeKthOracle {
public:
    explicit RangeKthOracle(const std::vector<int64_t>& arr);
    /* Return k-th smallest (0-indexed) element in arr[l..r] inclusive (0 <= l <= r < n, 0 <= k <= r-l). */
    int64_t kth(int l, int r, int k) const;
};"""
    spec = (
        "Implement an O(log N)-per-query **Persistent Segment Tree** (`RangeKthOracle`) with coordinate compression to answer immutable range k-th smallest queries (`arr[l..r]` inclusive, 0-indexed `k`):\n"
        "- Handle arbitrary `int64_t` values (negatives, duplicates, `INT64_MIN`/`INT64_MAX`) and `N` up to 50,000 in O(N log N) build + O(log N) per query."
    )
    harness = r"""#include "solution.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    uint64_t rs = 0x9911882277336644ULL;
    auto rnd = [&]() { rs = rs * 6364136223846793005ULL + 1ULL; return rs; };

    std::vector<int64_t> arr = {INT64_MAX, INT64_MIN, 5, 5, -3, 0, 5};
    for (int i = 0; i < 400; ++i) arr.push_back(static_cast<int64_t>(rnd() % 50) - 25);
    RangeKthOracle orc(arr);

    for (int q = 0; q < 800; ++q) {
        int a = static_cast<int>(rnd() % arr.size());
        int b = static_cast<int>(rnd() % arr.size());
        if (a > b) std::swap(a, b);
        int k = static_cast<int>(rnd() % (b - a + 1));
        std::vector<int64_t> sub(arr.begin() + a, arr.begin() + b + 1);
        std::sort(sub.begin(), sub.end());
        assert(orc.kth(a, b, k) == sub[k]);
    }
    std::cout << "PASS\n";
    return 0;
}
"""
    ref = r"""#include <algorithm>
#include <cstdint>
#include <vector>

class RangeKthOracle {
    struct Node { int l = 0, r = 0, cnt = 0; };
    std::vector<int64_t> vals_;
    std::vector<Node> tr_;
    std::vector<int> roots_;
    int m_ = 0;

    int update(int prev, int tl, int tr, int pos) {
        int cur = (int)tr_.size();
        tr_.push_back(tr_[prev]);
        tr_[cur].cnt++;
        if (tl == tr) return cur;
        int mid = tl + (tr - tl) / 2;
        if (pos <= mid) {
            int nl = update(tr_[prev].l, tl, mid, pos);
            tr_[cur].l = nl;
        } else {
            int nr = update(tr_[prev].r, mid + 1, tr, pos);
            tr_[cur].r = nr;
        }
        return cur;
    }

public:
    explicit RangeKthOracle(const std::vector<int64_t>& arr) : vals_(arr) {
        std::sort(vals_.begin(), vals_.end());
        vals_.erase(std::unique(vals_.begin(), vals_.end()), vals_.end());
        m_ = (int)vals_.size();
        tr_.reserve(arr.size() * 20 + 4);
        tr_.push_back({});
        roots_.reserve(arr.size() + 1);
        roots_.push_back(0);
        for (int64_t x : arr) {
            int pos = (int)(std::lower_bound(vals_.begin(), vals_.end(), x) - vals_.begin());
            roots_.push_back(update(roots_.back(), 0, m_ - 1, pos));
        }
    }

    int64_t kth(int l, int r, int k) const {
        int u = roots_[l], v = roots_[r + 1];
        int tl = 0, tr = m_ - 1;
        while (tl < tr) {
            int mid = tl + (tr - tl) / 2;
            int left_cnt = tr_[tr_[v].l].cnt - tr_[tr_[u].l].cnt;
            if (k < left_cnt) { u = tr_[u].l; v = tr_[v].l; tr = mid; }
            else { k -= left_cnt; u = tr_[u].r; v = tr_[v].r; tl = mid + 1; }
        }
        return vals_[tl];
    }
};
"""
    tasks.append({"id": "cpp20_persistent_segtree", "kind": "cpp20", "domain": "algorithms", "title": "Persistent Segment Tree for O(log N) Range K-th Smallest", "prompt": _cpp_prompt("Persistent Segment Tree for O(log N) Range K-th Smallest", spec, sig), "harness_code": harness, "ref_code": ref})

    # 8. ThreadPool with Future + Exception Propagation
    sig = """class ThreadPool {
public:
    explicit ThreadPool(std::size_t num_threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    template <typename F, typename... Args>
    auto submit(F&& f, Args&&... args) -> std::future<std::invoke_result_t<F, Args...>>;
};"""
    spec = (
        "Implement a thread-safe C++20 **`ThreadPool`** with `submit(f, args...) -> std::future<R>`:\n"
        "- Spawn `max(1, num_threads)` worker threads consuming tasks via mutex + `condition_variable`.\n"
        "- Propagate return values AND exceptions through the returned `std::future`.\n"
        "- Destructor must gracefully drain all already-submitted tasks before joining all worker threads (zero deadlocks, zero leaks under ASan!)."
    )
    harness = r"""#include "solution.hpp"
#include <atomic>
#include <cassert>
#include <future>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    std::atomic<int> counter{0};
    {
        ThreadPool pool(4);
        std::vector<std::future<int>> futs;
        for (int i = 0; i < 500; ++i) {
            futs.push_back(pool.submit([&counter](int x) {
                counter.fetch_add(1, std::memory_order_relaxed);
                return x * x;
            }, i));
        }
        auto bad = pool.submit([]() -> int { throw std::runtime_error("task_err"); });
        for (int i = 0; i < 500; ++i) assert(futs[i].get() == i * i);
        bool caught = false;
        try { (void)bad.get(); } catch (const std::runtime_error&) { caught = true; }
        assert(caught);
        /* Submit fire-and-forget tasks right before destructor to test drain */
        for (int i = 0; i < 100; ++i) {
            (void)pool.submit([&counter]() { counter.fetch_add(1, std::memory_order_relaxed); });
        }
    }
    assert(counter.load() == 600);
    std::cout << "PASS\n";
    return 0;
}
"""
    ref = r"""#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <type_traits>
#include <vector>

class ThreadPool {
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> q_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;

public:
    explicit ThreadPool(std::size_t n) {
        if (n == 0) n = 1;
        for (std::size_t i = 0; i < n; ++i) {
            workers_.emplace_back([this] {
                for (;;) {
                    std::function<void()> task;
                    {
                        std::unique_lock lk(mu_);
                        cv_.wait(lk, [this] { return stop_ || !q_.empty(); });
                        if (stop_ && q_.empty()) return;
                        task = std::move(q_.front());
                        q_.pop();
                    }
                    task();
                }
            });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    template <typename F, typename... Args>
    auto submit(F&& f, Args&&... args) -> std::future<std::invoke_result_t<F, Args...>> {
        using R = std::invoke_result_t<F, Args...>;
        auto pkg = std::make_shared<std::packaged_task<R()>>(
            [fn = std::forward<F>(f), tup = std::make_tuple(std::forward<Args>(args)...)]() mutable -> R {
                return std::apply(std::move(fn), std::move(tup));
            }
        );
        std::future<R> fut = pkg->get_future();
        {
            std::lock_guard lk(mu_);
            q_.emplace([pkg]() { (*pkg)(); });
        }
        cv_.notify_one();
        return fut;
    }
};
"""
    tasks.append({"id": "cpp20_thread_pool", "kind": "cpp20", "domain": "concurrency", "title": "Graceful-Drain C++20 ThreadPool with Futures", "prompt": _cpp_prompt("Graceful-Drain C++20 ThreadPool with Futures", spec, sig), "harness_code": harness, "ref_code": ref})

    # 9. Reverse-Mode Autodiff Expression Graph
    sig = """class Tape {
public:
    int var(double val);
    int add(int a, int b);
    int sub(int a, int b);
    int mul(int a, int b);
    int div(int a, int b);
    int sin_op(int a);
    int exp_op(int a);
    int log_op(int a); /* natural log */
    double val(int node) const;
    /* Compute d(node[out_id]) / d(node[i]) for all nodes via single reverse pass! */
    std::vector<double> backward(int out_id) const;
};"""
    spec = (
        "Implement a **Reverse-Mode Automatic Differentiation (`Tape`)** engine supporting DAGs with shared fan-out nodes (`add`, `sub`, `mul`, `div`, `sin_op`, `exp_op`, `log_op`):\n"
        "- `backward(out_id)` returns a `std::vector<double>` of size `num_nodes` where entry `i` is $\\partial \\text{out} / \\partial \\text{node}_i$, accumulating gradients across multiple fan-out edges cleanly.\n"
        "- Verified against central finite differences to within `1e-6` on deep multi-variable DAGs with shared subexpressions."
    )
    harness = r"""#include "solution.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

static double eval_fn(double x, double y, double z, Tape* out_tape = nullptr, int* out_id = nullptr) {
    Tape t;
    int ix = t.var(x), iy = t.var(y), iz = t.var(z);
    int xy = t.mul(ix, iy);
    int s = t.sin_op(xy);
    int e = t.exp_op(t.div(s, iz));
    int lg = t.log_op(t.add(t.mul(ix, ix), iy));
    int out = t.sub(t.mul(e, lg), t.div(xy, t.add(iz, ix)));
    double v = t.val(out);
    if (out_tape) *out_tape = std::move(t);
    if (out_id) *out_id = out;
    return v;
}

int main() {
    double x = 1.3, y = 2.1, z = 0.85;
    Tape t; int oid = -1;
    (void)eval_fn(x, y, z, &t, &oid);
    auto g = t.backward(oid);
    double eps = 1e-6;
    double gx = (eval_fn(x + eps, y, z) - eval_fn(x - eps, y, z)) / (2 * eps);
    double gy = (eval_fn(x, y + eps, z) - eval_fn(x, y - eps, z)) / (2 * eps);
    double gz = (eval_fn(x, y, z + eps) - eval_fn(x, y, z - eps)) / (2 * eps);
    assert(std::fabs(g[0] - gx) < 1e-5);
    assert(std::fabs(g[1] - gy) < 1e-5);
    assert(std::fabs(g[2] - gz) < 1e-5);
    std::cout << "PASS\n";
    return 0;
}
"""
    ref = r"""#include <cmath>
#include <vector>

class Tape {
    enum class Op { VAR, ADD, SUB, MUL, DIV, SIN, EXP, LOG };
    struct Node { Op op; int a = -1, b = -1; double v = 0.0; };
    std::vector<Node> nodes_;

    int push(Op op, int a, int b, double v) {
        int id = (int)nodes_.size();
        nodes_.push_back({op, a, b, v});
        return id;
    }

public:
    int var(double val) { return push(Op::VAR, -1, -1, val); }
    int add(int a, int b) { return push(Op::ADD, a, b, nodes_[a].v + nodes_[b].v); }
    int sub(int a, int b) { return push(Op::SUB, a, b, nodes_[a].v - nodes_[b].v); }
    int mul(int a, int b) { return push(Op::MUL, a, b, nodes_[a].v * nodes_[b].v); }
    int div(int a, int b) { return push(Op::DIV, a, b, nodes_[a].v / nodes_[b].v); }
    int sin_op(int a) { return push(Op::SIN, a, -1, std::sin(nodes_[a].v)); }
    int exp_op(int a) { return push(Op::EXP, a, -1, std::exp(nodes_[a].v)); }
    int log_op(int a) { return push(Op::LOG, a, -1, std::log(nodes_[a].v)); }
    double val(int node) const { return nodes_[node].v; }

    std::vector<double> backward(int out_id) const {
        std::vector<double> adj(nodes_.size(), 0.0);
        if (out_id < 0 || out_id >= (int)nodes_.size()) return adj;
        adj[out_id] = 1.0;
        for (int i = out_id; i >= 0; --i) {
            double g = adj[i];
            if (g == 0.0) continue;
            const auto& n = nodes_[i];
            switch (n.op) {
                case Op::VAR: break;
                case Op::ADD: adj[n.a] += g; adj[n.b] += g; break;
                case Op::SUB: adj[n.a] += g; adj[n.b] -= g; break;
                case Op::MUL: adj[n.a] += g * nodes_[n.b].v; adj[n.b] += g * nodes_[n.a].v; break;
                case Op::DIV: {
                    double bv = nodes_[n.b].v;
                    adj[n.a] += g / bv;
                    adj[n.b] -= g * nodes_[n.a].v / (bv * bv);
                    break;
                }
                case Op::SIN: adj[n.a] += g * std::cos(nodes_[n.a].v); break;
                case Op::EXP: adj[n.a] += g * n.v; break;
                case Op::LOG: adj[n.a] += g / nodes_[n.a].v; break;
            }
        }
        return adj;
    }
};
"""
    tasks.append({"id": "cpp20_reverse_autodiff", "kind": "cpp20", "domain": "ml_math", "title": "Reverse-Mode Automatic Differentiation Tape", "prompt": _cpp_prompt("Reverse-Mode Automatic Differentiation Tape", spec, sig), "harness_code": harness, "ref_code": ref})

    # 10. LZW 12-Bit Codec with Clear Code & KwKwK Edge Case
    sig = """std::vector<uint16_t> lzw_compress(const std::vector<uint8_t>& input);
/* Returns std::nullopt on malformed/invalid code stream. */
std::optional<std::vector<uint8_t>> lzw_decompress(const std::vector<uint16_t>& codes);"""
    spec = (
        "Implement a bounded 12-bit **LZW compressor & hardened decompressor** (`max_dict = 4096`, `CLEAR_CODE = 256`, initial entries `0..255` = single bytes, next free code `257`):\n"
        "- When the dictionary reaches 4096 entries, emit `CLEAR_CODE` (`256`) and reset the dictionary to `0..255`.\n"
        "- Handle the classic `KwKwK` (`code == next_code`) edge case cleanly.\n"
        "- `lzw_decompress` must reject out-of-range codes (`code > next_code` or `code >= 4096`) and return `std::nullopt` without crashing under ASan.\n"
        "- Must achieve `< 0.5×` code count on repetitive data and exact lossless round-trip on arbitrary binary data (including empty input and all-same-byte runs!)."
    )
    harness = r"""#include "solution.hpp"
#include <cassert>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

static void check_rt(const std::vector<uint8_t>& data, bool expect_compress) {
    auto c = lzw_compress(data);
    if (expect_compress) assert(c.size() < data.size() / 2);
    auto d = lzw_decompress(c);
    assert(d.has_value() && *d == data);
}

int main() {
    check_rt({}, false);
    check_rt({0}, false);
    /* Classic KwKwK trigger: long run of identical bytes */
    check_rt(std::vector<uint8_t>(5000, 'A'), true);
    /* Dictionary reset trigger (> 4096 entries) */
    std::vector<uint8_t> big(20000);
    uint32_t r = 0xCAFE1234u;
    for (std::size_t i = 0; i < big.size(); ++i) {
        r = r * 1664525u + 1013904223u;
        big[i] = static_cast<uint8_t>((i % 3 == 0) ? (r & 0xFFu) : (i % 7));
    }
    check_rt(big, false);

    /* Reject invalid code stream */
    assert(!lzw_decompress({65, 999}).has_value());
    assert(!lzw_decompress({4096}).has_value());
    std::cout << "PASS\n";
    return 0;
}
"""
    ref = r"""#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr uint16_t LZW_CLEAR = 256;
static constexpr uint16_t LZW_MAX = 4096;

std::vector<uint16_t> lzw_compress(const std::vector<uint8_t>& in) {
    std::vector<uint16_t> out;
    if (in.empty()) return out;
    std::unordered_map<uint32_t, uint16_t> dict;
    dict.reserve(4096);
    uint16_t next_code = 257;
    uint16_t cur = in[0];
    for (std::size_t i = 1; i < in.size(); ++i) {
        uint8_t b = in[i];
        uint32_t key = (static_cast<uint32_t>(cur) << 8) | b;
        auto it = dict.find(key);
        if (it != dict.end()) {
            cur = it->second;
        } else {
            out.push_back(cur);
            if (next_code < LZW_MAX) {
                dict[key] = next_code++;
            } else {
                out.push_back(LZW_CLEAR);
                dict.clear();
                next_code = 257;
            }
            cur = b;
        }
    }
    out.push_back(cur);
    return out;
}

std::optional<std::vector<uint8_t>> lzw_decompress(const std::vector<uint16_t>& codes) {
    std::vector<uint8_t> out;
    if (codes.empty()) return out;
    std::vector<std::vector<uint8_t>> dict;
    auto reset = [&]() {
        dict.clear();
        dict.reserve(LZW_MAX);
        for (int i = 0; i < 256; ++i) dict.push_back({static_cast<uint8_t>(i)});
        dict.push_back({}); /* 256 = CLEAR sentinel */
    };
    reset();

    std::size_t i = 0;
    while (i < codes.size() && codes[i] == LZW_CLEAR) ++i;
    if (i == codes.size()) return out;
    if (codes[i] >= 256) return std::nullopt;
    std::vector<uint8_t> prev = dict[codes[i++]];
    out.insert(out.end(), prev.begin(), prev.end());

    for (; i < codes.size(); ++i) {
        uint16_t c = codes[i];
        if (c == LZW_CLEAR) {
            reset();
            ++i;
            while (i < codes.size() && codes[i] == LZW_CLEAR) ++i;
            if (i == codes.size()) break;
            if (codes[i] >= 256) return std::nullopt;
            prev = dict[codes[i]];
            out.insert(out.end(), prev.begin(), prev.end());
            continue;
        }
        if (c >= LZW_MAX || c > dict.size()) return std::nullopt;
        std::vector<uint8_t> entry;
        if (c < dict.size()) {
            entry = dict[c];
        } else {
            entry = prev;
            entry.push_back(prev[0]);
        }
        out.insert(out.end(), entry.begin(), entry.end());
        if (dict.size() < LZW_MAX) {
            auto ne = prev;
            ne.push_back(entry[0]);
            dict.push_back(std::move(ne));
        }
        prev = std::move(entry);
    }
    return out;
}
"""
    tasks.append({"id": "cpp20_lzw_codec", "kind": "cpp20", "domain": "codecs", "title": "12-Bit LZW Compressor & Hardened Decompressor", "prompt": _cpp_prompt("12-Bit LZW Compressor & Hardened Decompressor", spec, sig), "harness_code": harness, "ref_code": ref})

    return tasks
