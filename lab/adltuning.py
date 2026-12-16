# Reads what the driver's tuning page allows on the reference PC's Radeon RX 7900 GRE and what is set now
# (Overdrive 8, from the driver's own library atiadlxx.dll): the core's and the memory's highest clocks, the
# power limit, the memory's timing. Reads only: it sets nothing. `lab/adlclocks.py` reads the clocks the card
# runs at meanwhile.
#   python -I lab/adltuning.py
import ctypes
import sys

# Overdrive 8's settings named here, by their place in its table (adl_defines.h, OD8_*).
SETTINGS = [(0, "the core's highest clock, MHz"), (1, "the core's lowest clock, MHz"), (8, "the memory's highest clock, MHz"),
            (9, "the power limit, % more"), (14, "the memory's timing (1: fast)"), (37, "the core's highest millivolts")]
TABLE = 256  # more places than a driver's table has; COUNT is how many a call asks for
COUNT = 72


class AdapterInfo(ctypes.Structure):
    _fields_ = [("iSize", ctypes.c_int), ("iAdapterIndex", ctypes.c_int), ("strUDID", ctypes.c_char * 256),
                ("iBusNumber", ctypes.c_int), ("iDeviceNumber", ctypes.c_int), ("iFunctionNumber", ctypes.c_int),
                ("iVendorID", ctypes.c_int), ("strAdapterName", ctypes.c_char * 256),
                ("strDisplayName", ctypes.c_char * 256), ("iPresent", ctypes.c_int), ("iExist", ctypes.c_int),
                ("strDriverPath", ctypes.c_char * 256), ("strDriverPathExt", ctypes.c_char * 256),
                ("strPNPString", ctypes.c_char * 256), ("iOSDisplayIndex", ctypes.c_int)]


class Limit(ctypes.Structure):
    _fields_ = [("feature", ctypes.c_int), ("least", ctypes.c_int), ("most", ctypes.c_int), ("default", ctypes.c_int)]


class Limits(ctypes.Structure):
    _fields_ = [("count", ctypes.c_int), ("capabilities", ctypes.c_int), ("table", Limit * TABLE)]


class Current(ctypes.Structure):
    _fields_ = [("count", ctypes.c_int), ("table", ctypes.c_int * TABLE)]


libc = ctypes.cdll.msvcrt
libc.malloc.restype = ctypes.c_void_p
libc.malloc.argtypes = [ctypes.c_size_t]
MALLOC = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)


@MALLOC
def alloc(size):
    return libc.malloc(size)


adl = ctypes.CDLL("atiadlxx.dll")
adl.ADL2_Main_Control_Create.argtypes = [MALLOC, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
adl.ADL2_Adapter_NumberOfAdapters_Get.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
adl.ADL2_Adapter_AdapterInfo_Get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
adl.ADL2_Overdrive8_Init_Setting_Get.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(Limits)]
adl.ADL2_Overdrive8_Current_Setting_Get.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(Current)]

context = ctypes.c_void_p()
if adl.ADL2_Main_Control_Create(alloc, 1, ctypes.byref(context)) != 0:
    sys.exit("ADL2_Main_Control_Create failed")
count = ctypes.c_int()
adl.ADL2_Adapter_NumberOfAdapters_Get(context, ctypes.byref(count))
infos = (AdapterInfo * count.value)()
adl.ADL2_Adapter_AdapterInfo_Get(context, ctypes.cast(infos, ctypes.c_void_p), ctypes.sizeof(infos))
for info in infos:
    had, now = Limits(count=COUNT), Current(count=COUNT)
    if b"7900" in info.strAdapterName and adl.ADL2_Overdrive8_Init_Setting_Get(context, info.iAdapterIndex, ctypes.byref(had)) == 0 \
            and adl.ADL2_Overdrive8_Current_Setting_Get(context, info.iAdapterIndex, ctypes.byref(now)) == 0:
        print(f"adapter {info.iAdapterIndex}: {info.strAdapterName.decode()}")
        for place, what in SETTINGS:
            limit = had.table[place]
            print(f"  {what}: {now.table[place]} now, {limit.default} by default, {limit.least} to {limit.most}")
        break
else:
    sys.exit("no RX 7900 adapter answered ADL2_Overdrive8_Init_Setting_Get")
