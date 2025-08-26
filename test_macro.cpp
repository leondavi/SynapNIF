#include <iostream>

int main() {
#ifdef USE_PYTORCH
    std::cout << "USE_PYTORCH is defined" << std::endl;
#else
    std::cout << "USE_PYTORCH is NOT defined" << std::endl;
#endif
    return 0;
}
