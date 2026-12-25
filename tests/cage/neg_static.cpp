namespace minicomm_cage_test {
int g_forbidden_mutable_counter = 1;

int bump_forbidden_counter() {
  return ++g_forbidden_mutable_counter;
}
}  // namespace minicomm_cage_test
