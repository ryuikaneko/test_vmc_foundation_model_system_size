#include "vmc/fixture_io.hpp"
#include "vmc/sampler.hpp"
#include "vmc/streaming.hpp"
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <mpi.h>
int main(int argc,char**argv){MPI_Init(&argc,&argv);int rank=0,size=1;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);if(argc<3){if(rank==0)std::cerr<<"usage: vmc_mpi_fixture FIXTURE NSAMP [THERM_SWEEPS] [STRIDE_SWEEPS]\n";MPI_Finalize();return 2;}try{auto f=vmc::read_golden_fixture(argv[1]);std::uint64_t ns=std::strtoull(argv[2],nullptr,10);std::size_t therm=argc>3?std::strtoull(argv[3],nullptr,10):10;std::size_t stride=argc>4?std::strtoull(argv[4],nullptr,10):1;vmc::PersistentWalker w(f.model,f.spins);vmc::Sampler s(f.model,std::move(w),12345u+7919u*std::uint64_t(rank));s.sweeps(therm);vmc::SRAccumulator local(0);for(std::uint64_t k=std::uint64_t(rank);k<ns;k+=std::uint64_t(size))local.add(s.sample_energy_after_stride(stride),{});auto global=vmc::global_allreduce(local);auto res=global.finalize();if(rank==0)std::cout<<std::setprecision(17)<<"samples="<<res.count<<" E_mean="<<res.mean_energy.real()<<" "<<res.mean_energy.imag()<<"\n";MPI_Finalize();return 0;}catch(const std::exception&e){std::cerr<<"rank "<<rank<<": "<<e.what()<<"\n";MPI_Abort(MPI_COMM_WORLD,1);return 1;}}
