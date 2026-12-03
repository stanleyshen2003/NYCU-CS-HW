#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

typedef struct {
    pthread_t thread_id;
    int thread_num;
    double time_wait;
    int sched_policy;
    int sched_priority;
    pthread_barrier_t *barrier;
} thread_info_t;

void parse_args(int argc, char *argv[], int *num_threads, double *time_wait, 
                int **policies, int **priorities) {
    char *policies_str = NULL;
    char *priorities_str = NULL;
    
    // parse args
    int opt;
    while ((opt = getopt(argc, argv, "n:t:s:p:")) != -1) {
        switch (opt) {
            case 'n':
                *num_threads = atoi(optarg);
                break;
            case 't':
                *time_wait = atof(optarg);
                break;
            case 's':
                policies_str = optarg;
                break;
            case 'p':
                priorities_str = optarg;
                break;
        }
    }

    // allocate memory for policies and priorities
    *policies = malloc(*num_threads * sizeof(int));
    *priorities = malloc(*num_threads * sizeof(int));

    // parse comma-separated values
    char *temp_policies = policies_str;
    char *temp_priorities = priorities_str;
    char *policy, *priority;
    for (int i = 0; i < *num_threads; i++) {
        policy = strtok_r(i == 0 ? policies_str : NULL, ",", &temp_policies);
        priority = strtok_r(i == 0 ? priorities_str : NULL, ",", &temp_priorities);
        (*policies)[i] = strcmp(policy, "FIFO") == 0 ? SCHED_FIFO : SCHED_OTHER;
        (*priorities)[i] = atoi(priority);
    }
}

void set_thread_attributes(pthread_attr_t *attr, int sched_policy, int sched_priority) {
    pthread_attr_init(attr);
    
    // set CPU affinity to only CPU 0 
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(0, &cpuset);
    pthread_attr_setaffinity_np(attr, sizeof(cpu_set_t), &cpuset);

    // set FIFO priority and attribute
    if (sched_policy == SCHED_FIFO) {
        struct sched_param param;
        param.sched_priority = sched_priority;
        pthread_attr_setschedpolicy(attr, SCHED_FIFO);
        pthread_attr_setschedparam(attr, &param);
        pthread_attr_setinheritsched(attr, PTHREAD_EXPLICIT_SCHED);
    }
    else {
        struct sched_param param;
        param.sched_priority = -1;
        pthread_attr_setschedpolicy(attr, SCHED_OTHER);
        pthread_attr_setschedparam(attr, &param);
        pthread_attr_setinheritsched(attr, PTHREAD_EXPLICIT_SCHED);
    }
}

void *thread_func(void *arg) {
    thread_info_t *tinfo = (thread_info_t *)arg;
    struct timespec start, current;
    
    /* 1. Wait until all threads are ready */
    pthread_barrier_wait(tinfo->barrier);

    /* 2. Do the task */ 
    for (int i = 0; i < 3; i++) {
        printf("Thread %d is running\n", tinfo->thread_num);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &start);
        double elapsed = 0;

        /* Busy for <time_wait> seconds */
        while (elapsed < tinfo->time_wait) {
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &current);
            elapsed = current.tv_sec - start.tv_sec + 
                     (current.tv_nsec - start.tv_nsec) / 1000000000.0;
        }
    }

    /* 3. Exit the function  */
    return NULL;
}

int main(int argc, char *argv[]) {
    
    // parse program arguments
    int num_threads;
    double time_wait;
    int *policies;
    int *priorities;

    parse_args(argc, argv, &num_threads, &time_wait, &policies, &priorities);

    // initialize barrier to synchronize threads
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, num_threads);

    // create thread info
    thread_info_t *tinfo = calloc(num_threads, sizeof(*tinfo));

    // create threads
    for (int i = 0; i < num_threads; i++) {
        tinfo[i].thread_num = i;
        tinfo[i].time_wait = time_wait;
        tinfo[i].barrier = &barrier;
        tinfo[i].sched_policy = policies[i];
        tinfo[i].sched_priority = priorities[i];

        // set attributes to each thread, including CPU affinity and scheduling
        pthread_attr_t attr;
        set_thread_attributes(&attr, tinfo[i].sched_policy, tinfo[i].sched_priority);
        
        // start the thread
        pthread_create(&tinfo[i].thread_id, &attr, thread_func, &tinfo[i]);
        pthread_attr_destroy(&attr);
    }

    // wait for all threads to finish
    for (int i = 0; i < num_threads; i++) {
        pthread_join(tinfo[i].thread_id, NULL);
    }

    // clean up
    pthread_barrier_destroy(&barrier);
    free(tinfo);
    free(policies);
    free(priorities);

    return 0;
}