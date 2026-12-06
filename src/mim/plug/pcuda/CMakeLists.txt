add_mim_plugin(pcuda
    SOURCES
        pcuda.cpp
)

add_mim_runtime(pcuda
    SOURCES
        rt/mim_pcuda_rt.c
)
