#pragma once

#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>

template<typename T>
class threadsafe_queue{
  private:
    // please complete
    mutable std::muted mutex;
    std::queue<T> data_queue;
    std::condition_variable data_cond;

  public:
    threadsafe_queue() {}

    threadsafe_queue(const threadsafe_queue& other){
        // please complete
        // First locks the "other" mutex, and sets the class data_queue variable to the one
        // inherent to the provided "other" threadsafe_queue. The lock is still used to
        // avoid conflict even though "other" is const.
        std::lock_guard<std::mutex> lock(other.mutex);
        data_queue = other.data_queue;
    }

    threadsafe_queue& operator=(const threadsafe_queue&) = delete;

    void push(T new_value){
        // please complete
        std::lock_guard<std::mutex> lock(mutex);
        data_queue.push(new_value);
        data_cond.notify_one()
    }

    bool try_pop(T& value){
        // please complete
        // From script:
        // to-do: this function does not block,
        // if the queue is empty, it returns false, otherwise
        // it writes the front of the queue in `value` and returns true
        std::lock_guard<std::mutex> lock(mutex);
        if (data_queue.empty()){
            return False;
        }
        else{
            value = data_queue.front();
            data_queue.pop();
            return True;
        }
    }

    void wait_and_pop(T& value){
	    // please complete
        // unique_lock needs to be used isntead of lock_guard to avoid conflicts while waiting
        std::unique_lock<std::mutex> lock(mutex);
        data_cond.wait(lock);
        value = data_queue.front();
        data_queue.pop();
    }

    std::shared_ptr<T> wait_and_pop(){
	    // please complete
        std::unique_lock<std::mutex> lock(mutex);
        data_cond.wait(lock);
        auto front_value = std::make_shared<T>(data_queue.front());
        data_queue.pop();
        return front_value;
    }

    bool empty() const{
	    // please complete
        std::lock_guard<std::mutex> lock(other.mutex);
        return data_queue.empty();
    }
};
