-module(test_manual_nif).
-export([test/0]).

% Test the manually compiled NIF
test() ->
    % First try to load the manually compiled NIF
    Path = code:priv_dir(synapnif) ++ "/test_nif",
    io:format("Loading NIF from: ~s~n", [Path]),
    case erlang:load_nif(Path, 0) of
        ok ->
            io:format("Manual NIF loaded successfully~n"),
            % Test if PyTorch support is available
            try 
                Result = test_torch_nif(),
                io:format("Test result: ~p~n", [Result])
            catch
                error:undef ->
                    io:format("Function test_torch_nif/0 not found - NIF not loaded properly~n")
            end;
        {error, {reload, _}} ->
            io:format("NIF already loaded, trying function directly~n"),
            try 
                Result = test_torch_nif(),
                io:format("Test result: ~p~n", [Result])
            catch
                error:undef ->
                    io:format("Function test_torch_nif/0 not found~n")
            end;
        Error ->
            io:format("Failed to load NIF: ~p~n", [Error])
    end.

% Dummy function to be replaced by NIF
test_torch_nif() ->
    erlang:nif_error(nif_not_loaded).
