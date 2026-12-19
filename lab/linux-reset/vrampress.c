// vrampress: takes VRAM beside a running engine, as a desktop program does, and keeps it in use.
//   vrampress MB_TOTAL STEP_MB WAIT_S HOLD_S
// After WAIT_S seconds it allocates device-local memory in STEP_MB blocks up to MB_TOTAL (one block every 100 ms),
// fills every block with the GPU each 200 ms (so amdgpu must keep them resident), holds for HOLD_S seconds, exits.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s -> %d\n", #x, r_); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: vrampress MB_TOTAL STEP_MB WAIT_S HOLD_S\n"); return 2; }
    int total = atoi(argv[1]), step = atoi(argv[2]); double wait = atof(argv[3]), hold = atof(argv[4]);
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "vrampress", 1, 0, 0, VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &ai };
    VkInstance inst; CK(vkCreateInstance(&ici, 0, &inst));
    uint32_t n = 8; VkPhysicalDevice pds[8]; CK(vkEnumeratePhysicalDevices(inst, &n, pds));
    VkPhysicalDevice pd = 0;
    for (uint32_t i = 0; i < n; i++) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p); if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) pd = pds[i]; }
    if (!pd) { fprintf(stderr, "no discrete GPU\n"); return 1; }
    uint32_t qn = 16; VkQueueFamilyProperties qf[16]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf);
    uint32_t fam = 0; for (uint32_t i = 0; i < qn; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { fam = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, fam, 1, &prio };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, 0, 0, 1, &qci };
    VkDevice dev; CK(vkCreateDevice(pd, &dci, 0, &dev));
    VkQueue q; vkGetDeviceQueue(dev, fam, 0, &q);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint32_t mt = 0; for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if (mp.memoryTypes[i].propertyFlags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) { mt = i; break; }
    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, fam };
    VkCommandPool pool; CK(vkCreateCommandPool(dev, &pci, 0, &pool));
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence; CK(vkCreateFence(dev, &fci, 0, &fence));
    int nb = total / step; VkBuffer *bufs = calloc(nb, sizeof *bufs); VkDeviceMemory *mems = calloc(nb, sizeof *mems); int have = 0;
    double t0 = now(), next_alloc = t0 + wait, next_fill = t0 + wait;
    printf("vrampress: %d MB in %d MB blocks after %.1f s, held %.1f s\n", total, step, wait, hold); fflush(stdout);
    while (now() - t0 < wait + hold) {
        double t = now();
        if (t >= next_alloc && have < nb) {
            VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, (VkDeviceSize)step << 20, VK_BUFFER_USAGE_TRANSFER_DST_BIT };
            CK(vkCreateBuffer(dev, &bci, 0, &bufs[have]));
            VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, bufs[have], &mr);
            VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, mt };
            VkResult r = vkAllocateMemory(dev, &mai, 0, &mems[have]);
            if (r != VK_SUCCESS) { printf("%.1f s: allocation %d failed (%d)\n", t - t0, have, r); vkDestroyBuffer(dev, bufs[have], 0); nb = have; }
            else { CK(vkBindBufferMemory(dev, bufs[have], mems[have], 0)); have++; printf("%.1f s: holding %d MB\n", t - t0, have * step); fflush(stdout); }
            next_alloc = t + 0.1;
        }
        if (t >= next_fill && have > 0) {
            VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, 0, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
            CK(vkBeginCommandBuffer(cb, &bi));
            for (int i = 0; i < have; i++) vkCmdFillBuffer(cb, bufs[i], 0, VK_WHOLE_SIZE, (uint32_t)i);
            CK(vkEndCommandBuffer(cb));
            VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb };
            double s0 = now();
            CK(vkQueueSubmit(q, 1, &si, fence));
            VkResult w = vkWaitForFences(dev, 1, &fence, VK_TRUE, 20000000000ull);
            double s1 = now();
            if (w != VK_SUCCESS) { printf("%.1f s: fill wait -> %d\n", s1 - t0, w); fflush(stdout); return 1; }
            if (s1 - s0 > 0.5) { printf("%.1f s: a fill took %.2f s\n", s1 - t0, s1 - s0); fflush(stdout); }
            vkResetFences(dev, 1, &fence); vkResetCommandBuffer(cb, 0);
            next_fill = s1 + 0.2;
        }
        usleep(20000);
    }
    printf("vrampress: done, held %d MB\n", have * step);
    return 0;
}
