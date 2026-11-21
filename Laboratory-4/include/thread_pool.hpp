#pragma once

#include <atomic>
#include <functional>
#include <vector>
#include <chrono>

#include<join_threads.hpp>
#include<threadsafe_queue.hpp>

class thread_pool
{
  using task_type = std::function<void()>; // The previous definition of void() caused a critical compile error.

  std::atomic<bool> _done; // Flag that is set when the task is complete
  std::atomic<std::size_t> _pending;
  threadsafe_queue<task_type> _queue;
  std::vector<std::thread> _threads;

  join_threads _joiner;

  void worker_thread(){
    while(!_done.load()){ // Run until it's complete
      task_type task;
      if (_queue.try_pop(task)){ // As defined in threadsafe_queue, returns True if the task could be assigned and False otherwise
        task(); // Runs the task
        _pending -= 1; // The task is complete by now, so it's no longer pending. Remove 1 from the counter of pending tasks.
      }
      else{
        // Returns the context to the OS if it could not be assigned
        std::this_thread::yield();
      }
    }
  }

  public:
  thread_pool(size_t num_threads = std::thread::hardware_concurrency()) : _done(false), _pending(0), _joiner(_threads){ // Initializes the variables in the constructor
      // complete
    if (num_threads == 0){
      num_threads = 1;
    }

    for (std::size_t i = 0; i < num_threads; ++i){ // Runs once per worker
      _threads.emplace_back(&thread_pool::worker_thread, this); // Starts running a thread
    }
  }

  ~thread_pool(){
    wait();
    _done.store(true);
  }

  void wait(){
    // wait for completion - uses the less uptimal sleep_for function (Q2)
    // while(_pending.load() != 0){
    //   std::this_thread::sleep_for(std::chrono::milliseconds(10));
    // }
    // active waiting - avoids the sleep_for call (Q4)
    while(_pending.load() != 0){
      // As long as the amount of pending tasks is non-zero, yields execution from the waiting idle process.
      // Otherwise, it finishes the wait
      std::this_thread::yield();
    }
  }

  template<typename F>
    void submit(F f)
    {
	  // please complete
    _pending += 1; // Increments the amount of pending tasks by 1
    _queue.push(task_type(f)); // And pushes the task into the queue
    }
};
